"""A 1080p, 40-second, narrated scientific demo from verified frozen states.

All visual states are exact saved-policy replays. Only the presentation clock
is edited: actions 10--35 in the two repetitive failure tails are omitted,
with an explicit notice. The real final state at step36 is always shown.
"""
from pathlib import Path
from functools import lru_cache
import argparse
import hashlib
import json
import math
import subprocess
import wave

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'runs/demo'
DATA = json.loads((ROOT / 'assets/demo/verified_replays.json').read_text())
CASES = DATA['cases']
W, H, FPS, DURATION = 1920, 1080, 24, 40
BG = '#F3F6FA'
INK = '#152B45'
MUTED = '#61748A'
BLUE = '#1869C7'
GRAY = '#64748B'
GREEN = '#128463'
AMBER = '#AE612A'
LINE = '#DCE4ED'
COLORS = {'red': '#D85057', 'green': '#21A477', 'blue': '#337DE0',
          'purple': '#9670D3', 'yellow': '#E7B53E', 'grey': '#8594A7'}
ACTION = ['Turn left', 'Turn right', 'Move forward', 'Pick up', 'Drop', 'Toggle', 'Done']
CAPTIONS = [
    (0.15, 3.90, 'Two frozen policies, matched training budget, identical layouts.'),
    (4.10, 8.10, 'First, the blue box. FiLM reaches the target in five steps.'),
    (8.20, 11.80, 'The baseline repeats a turning loop.'),
    (11.90, 16.80, 'Repeated steps are skipped. It still times out at step thirty-six.'),
    (17.10, 22.00, 'Now, the green box. The baseline succeeds in six steps.'),
    (22.10, 25.80, 'FiLM gets stuck facing a red key.'),
    (25.90, 29.80, 'Repeated blocked moves are skipped. It also times out.'),
    (30.15, 34.80, 'FiLM improves average success, but does not fix every case.'),
    (34.95, 39.80, 'These selected examples illustrate behavior, not how often it occurs.'),
]


@lru_cache(None)
def font(size, bold=False):
    name = 'Cantarell-Bold.otf' if bold else 'Cantarell-Regular.otf'
    return ImageFont.truetype('/usr/share/fonts/opentype/cantarell/' + name, size)


def label(draw, xy, value, size=26, color=INK, bold=False, anchor=None):
    draw.text(xy, value, font=font(size, bold), fill=color, anchor=anchor)


def pill(draw, x, y, value, color=BLUE, fill='#EAF1FC', size=22, pad=17):
    length = draw.textlength(value, font=font(size, True)) + pad * 2
    draw.rounded_rectangle((x, y, x + length, y + 41), 20, fill=fill)
    label(draw, (x + pad, y + 5), value, size, color, True)
    return length


def wrapped(draw, text, size, max_width, bold=False):
    lines, current = [], ''
    for word in text.split():
        candidate = (current + ' ' + word).strip()
        if draw.textlength(candidate, font=font(size, bold)) > max_width and current:
            lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(current)
    return lines


def arrow(draw, cx, cy, radius, direction, fill='#DD545A'):
    # Official MiniGrid directions: east0, south1, west2, north3.
    theta = direction * math.pi / 2
    pts = []
    for x, y in [(1, 0), (-.67, -.65), (-.42, 0), (-.67, .65)]:
        pts.append((cx + radius * (x * math.cos(theta) - y * math.sin(theta)),
                    cy + radius * (x * math.sin(theta) + y * math.cos(theta))))
    draw.polygon(pts, fill=fill)


def object_icon(draw, x, y, side, kind, color, target=False):
    c = COLORS.get(color, '#8092A7')
    cx, cy = x + side / 2, y + side / 2
    if target:
        draw.rounded_rectangle((x + side * .08, y + side * .08,
                                x + side * .92, y + side * .92), side * .15,
                               fill='#E3F4ED', outline=GREEN, width=max(2, int(side * .028)))
    if kind == 'box':
        a, b = side * .26, side * .74
        draw.rounded_rectangle((x + a + 2, y + a + 4, x + b + 2, y + b + 4),
                               side * .065, fill='#D5DFEC')
        draw.rounded_rectangle((x + a, y + a, x + b, y + b), side * .065, fill=c)
        draw.line((x + a + side * .04, cy, x + b - side * .04, cy), fill='#FFFFFF', width=max(1, int(side * .026)))
        draw.line((cx, y + a + side * .03, cx, cy), fill='#FFFFFF', width=max(1, int(side * .02)))
    elif kind == 'ball':
        r = side * .25
        draw.ellipse((cx-r+2, cy-r+4, cx+r+2, cy+r+4), fill='#D5DFEC')
        draw.ellipse((cx-r, cy-r, cx+r, cy+r), fill=c)
        r2 = side * .065
        draw.ellipse((cx-r*.5-r2, cy-r*.5-r2, cx-r*.5+r2, cy-r*.5+r2), fill='#FFFFFF')
    elif kind == 'key':
        width = max(2, int(side * .09))
        r = side * .115
        draw.ellipse((cx-r, cy-side*.24-r, cx+r, cy-side*.24+r), outline=c, width=width)
        draw.line((cx, cy-side*.14, cx, cy+side*.24), fill=c, width=width)
        draw.line((cx, cy+side*.12, cx+side*.14, cy+side*.12), fill=c, width=width)
        draw.line((cx, cy+side*.24, cx+side*.14, cy+side*.24), fill=c, width=width)
    elif kind in ['door', 'goal']:
        draw.rounded_rectangle((x+side*.2, y+side*.18, x+side*.8, y+side*.82), side*.06, fill=c)


@lru_cache(200)
def board(key, step, local=False, pixels=456):
    state = CASES[key]['states'][step]
    scale = 2
    size = pixels * scale
    image = Image.new('RGB', (size, size), '#FFFFFF')
    d = ImageDraw.Draw(image)
    n = 7 if local else len(state['cells'])
    side = size / n
    mission = CASES[key]['mission'].split()
    target_color, target_type = mission[-2:]
    if local:
        # Exact symbolic observation: [x,y,object/color/state]. Index0 is unseen.
        from minigrid.core.constants import IDX_TO_OBJECT, IDX_TO_COLOR
        cells = []
        for y in range(n):
            cells.append([])
            for x in range(n):
                code = state['observation'][x][y]
                cells[y].append({'type': IDX_TO_OBJECT[code[0]], 'color': IDX_TO_COLOR[code[1]]})
    else:
        cells = state['cells']
    for y, row in enumerate(cells):
        for x, obj in enumerate(row):
            bounds = (int(x*side), int(y*side), int((x+1)*side), int((y+1)*side))
            kind = obj['type'] if obj else 'empty'
            if kind == 'wall':
                d.rectangle(bounds, fill='#C9D3DF')
                d.rectangle((bounds[0]+3,bounds[1]+3,bounds[2]-3,bounds[3]-3), fill='#D3DCE6')
            elif kind == 'unseen':
                d.rectangle(bounds, fill='#253A52')
            else:
                d.rectangle(bounds, fill='#F7FAFD', outline='#E0E7EF', width=2)
                if obj and kind not in ['empty', 'floor', 'agent']:
                    object_icon(d, x*side, y*side, side, kind, obj['color'],
                                not local and (obj['color'],kind) == (target_color,target_type))
    pos = [3, 6] if local else state['position']
    direction = 3 if local else state['direction']
    cx, cy = (pos[0]+.5)*side, (pos[1]+.5)*side
    if not local:
        r = side*.36
        d.ellipse((cx-r,cy-r,cx+r,cy+r), fill='#FBE7E8')
    arrow(d,cx,cy,side*.32,direction)
    return image.resize((pixels,pixels),Image.Resampling.LANCZOS)


def base_frame(t, section):
    image=Image.new('RGB',(W,H),BG)
    d=ImageDraw.Draw(image)
    d.rectangle((0,0,W,8),fill=BLUE)
    label(d,(64,35),'BABYAI',27,BLUE,True)
    label(d,(204,38),'LANGUAGE-CONDITIONED VISION',22,MUTED)
    label(d,(1856,40),section,22,MUTED,anchor='ra')
    # Quiet chapter navigation; the time bar represents playback, not inference.
    for x,txt,start,end in [(64,'SETUP',0,4),(284,'01  RECOVERY',4,17),(620,'02  COUNTEREXAMPLE',17,30),(1104,'TAKEAWAY',30,40)]:
        active=start <= t < end
        label(d,(x,876),txt,20,BLUE if active else '#8796A8',active)
    d.rounded_rectangle((64,920,1856,924),2,fill='#DCE5EF')
    d.rounded_rectangle((64,920,64+1792*min(1,t/40),924),2,fill=BLUE)
    label(d,(64,1031),'Frozen checkpoints · network seed 0 · full training data',19,MUTED)
    label(d,(1856,1031),'Edited replay · not an inference-speed benchmark',19,MUTED,anchor='ra')
    return image


def caption(image,t):
    d=ImageDraw.Draw(image)
    active=next((text for a,b,text in CAPTIONS if a <= t < b),None)
    if active:
        lines=wrapped(d,active,31,1660)
        for i,l in enumerate(lines):
            label(d,(960,947+i*38),l,31,INK,False,'ma')


def intro(t):
    im=base_frame(t,'CONTROLLED POLICY REPLAY')
    d=ImageDraw.Draw(im)
    label(d,(80,172),'Same layout.',100,INK,True)
    label(d,(80,290),'Different decisions.',100,BLUE,True)
    label(d,(86,451),'A recovery, then a counterexample.',33,MUTED)
    y=552
    for txt in ['Frozen policies','Matched training budget','Same unseen environments']:
        pill(d,86,y,txt,BLUE,'#E6EEF9',26,22);y+=71
    for x,v,title,color in [(1090,'baseline','Baseline',GRAY),(1474,'film','FiLM',BLUE)]:
        d.rounded_rectangle((x-22,230,x+322,650),22,fill='#FFFFFF')
        label(d,(x+150,259),title,33,color,True,'ma')
        im.paste(board(v+':5000006',0,pixels=300),(x,323))
    label(d,(1434,706),'Identical initial state',27,MUTED,anchor='ma')
    caption(im,t)
    return im


def played_step(elapsed,case):
    # 0..9 are shown in chronological order, then explicit jump to final36.
    if elapsed < .65:
        return 0
    shown=min(9,int((elapsed-.65)/.72)+1)
    if elapsed>=8.0:
        return case['length']
    return min(shown,case['length'])


def panel(image,x,variant,seed,elapsed):
    d=ImageDraw.Draw(image)
    key=f'{variant}:{seed}'
    case=CASES[key]
    step=played_step(elapsed,case)
    state=case['states'][step]
    success=case['success']
    done=step==case['length']
    repeating=not success and elapsed>=5.8 and not done
    color=BLUE if variant=='film' else GRAY
    d.rounded_rectangle((x+2,227,x+882,844),22,fill='#E6ECF3')
    d.rounded_rectangle((x,222,x+880,838),22,fill='#FFFFFF')
    d.rounded_rectangle((x,222,x+880,230),4,fill=color)
    label(d,(x+28,246),'FiLM' if variant=='film' else 'Baseline',40,color,True)
    status='SUCCESS' if done and success else 'TIMEOUT' if done else 'REPEATING' if repeating else 'RUNNING'
    statuscolor=GREEN if done and success else AMBER if done or repeating else MUTED
    statusfill='#E4F3ED' if done and success else '#FBEEE4' if done or repeating else '#F0F3F7'
    tw=d.textlength(status,font=font(23,True))+34
    pill(d,x+852-tw,251,status,statuscolor,statusfill,23)
    image.paste(board(key,step,pixels=456),(x+28,313))
    image.paste(board(key,step,True,224),(x+540,313))
    label(d,(x+28,778),'6×6 layout · analysis only',23,MUTED)
    label(d,(x+540,552),'7×7 local input',23,INK,True)
    label(d,(x+540,590),'Dark cells: unseen',20,MUTED)
    # Real action count and reward are never replaced by playback frame count.
    label(d,(x+540,637),f'STEP {step:02d} / 36',27,color,True)
    if done:
        label(d,(x+540,683),f'Return  {case["return"]:.3f}',26,statuscolor,True)
    elif step:
        executed=case['states'][step-1]['action']
        label(d,(x+540,683),ACTION[executed],24,MUTED)
    else:
        label(d,(x+540,683),'Starting state',24,MUTED)
    if not success and elapsed>=6.6:
        msg='Steps 10–35 omitted' if elapsed>=8 else 'Skipping repeated steps…'
        label(d,(x+540,733),msg,22,AMBER,True)
        kind='Turning loop' if seed==5000006 else 'Blocked forward moves'
        label(d,(x+540,767),kind,20,MUTED)
    elif done and success:
        label(d,(x+540,735),'Target reached',22,GREEN,True)


def case_scene(t,seed,start,number):
    elapsed=t-start
    mission=CASES[f'film:{seed}']['mission']
    section='01 / A RECOVERY' if number==1 else '02 / A COUNTEREXAMPLE'
    im=base_frame(t,section)
    d=ImageDraw.Draw(im)
    label(d,(64,103),'MISSION',20,MUTED,True)
    label(d,(64,140),mission,47,INK,True)
    label(d,(1856,135),f'S6N3 · environment seed {seed}',23,MUTED,anchor='ra')
    label(d,(1856,172),'Green outline: target · red arrow: agent',21,MUTED,anchor='ra')
    panel(im,64,'baseline',seed,elapsed)
    panel(im,976,'film',seed,elapsed)
    caption(im,t)
    return im


def outro(t):
    im=base_frame(t,'WHAT THESE CASES SHOW')
    d=ImageDraw.Draw(im)
    label(d,(80,129),'Better on average.',82,INK,True)
    label(d,(80,225),'Not infallible.',82,BLUE,True)
    label(d,(86,348),'V2 S6N3 success · same 300 unseen layouts per trained model',28,MUTED)
    for x,title,value,color in [(86,'Baseline','74.11%',GRAY),(674,'FiLM','83.11%',BLUE)]:
        d.rounded_rectangle((x,429,x+530,657),24,fill='#FFFFFF')
        label(d,(x+30,453),title,30,color,True)
        label(d,(x+30,504),value,80,color,True)
    pill(d,1302,500,'+9.00 pp',GREEN,'#E1F1E9',42,27)
    label(d,(86,703),'Mean across 3 training initializations; frozen evaluation results.',25,MUTED)
    label(d,(86,755),'A successful recovery does not imply that every failure is repaired.',31,INK,True)
    label(d,(86,807),'Selected cases illustrate behavior; they do not estimate its frequency.',25,MUTED)
    caption(im,t)
    return im


def frame(t):
    if t<4:return intro(t)
    if t<17:return case_scene(t,5000006,4,1)
    if t<30:return case_scene(t,5000050,17,2)
    return outro(t)


def write_subtitles():
    def clock(seconds):
        ms=round(seconds*1000);return f'{ms//3600000:02}:{ms//60000%60:02}:{ms//1000%60:02},{ms%1000:03}'
    (OUT/'BabyAI_Demo_Narrated.srt').write_text('\n\n'.join(
        f'{i}\n{clock(a)} --> {clock(b)}\n{text}' for i,(a,b,text) in enumerate(CAPTIONS,1))+'\n')
    (OUT/'Narration_English.txt').write_text('\n'.join(text for _,_,text in CAPTIONS)+'\n')


def render_video():
    writer=imageio.get_writer(OUT/'visuals.mp4',fps=FPS,codec='libx264',quality=None,
        macro_block_size=2,ffmpeg_log_level='error',output_params=[
            '-preset','medium','-crf','17','-pix_fmt','yuv420p','-threads','3','-movflags','+faststart'])
    for i in range(FPS*DURATION):
        writer.append_data(np.asarray(frame(i/FPS)))
        if i%240==0:print('Rendered',i,'/',FPS*DURATION,flush=True)
    writer.close()
    frame(12.6).save(OUT/'demo_poster.png')
    for timestamp in [1.5,7.4,13.0,20.8,26.0,31.5]:
        frame(timestamp).save(OUT/f'preview_{timestamp:04.1f}.png')
    thumbs=[frame(t).resize((640,360),Image.Resampling.LANCZOS) for t in [1.5,7.4,13.0,20.8,26.0,31.5]]
    sheet=Image.new('RGB',(1280,1080),'white')
    for i,thumb in enumerate(thumbs):sheet.paste(thumb,((i%2)*640,(i//2)*360))
    sheet.save(OUT/'Storyboard.png')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--preview-only',action='store_true')
    args=parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    write_subtitles()
    if args.preview_only:
        for t in [1.5,7.4,13.0,20.8,26.0,31.5]:frame(t).save(OUT/f'preview_{t:04.1f}.png')
    else:
        render_video()
    (OUT/'edit_plan.json').write_text(json.dumps({
        'duration_seconds':DURATION,'resolution':[W,H],'fps':FPS,
        'captions':[{'start':a,'end':b,'text':s} for a,b,s in CAPTIONS],
        'cases':[5000006,5000050],
        'omission_rule':'Show first9actions, mark omission of10–35, then show verified final state at36; successful trajectories shown completely.',
        'quantitative_source':'V2 new_confirm, full-data baseline and FiLM, three training initializations',
        'model_states_and_actions_edited':False,'new_performance_evaluation':False},indent=2)+'\n')
    print('VISUALS READY',flush=True)


if __name__=='__main__':main()
