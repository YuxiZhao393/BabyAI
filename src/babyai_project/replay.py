"""Replay and verify the eight selected qualitative cases from frozen policies."""
import argparse
import gzip
import json
from pathlib import Path

import gymnasium as gym
import minigrid  # noqa: F401
from PIL import Image, ImageDraw
import torch

from .common import ROOT, configure, observation_batch, write_json
from .evaluate import diagnostic_state
from .models import build_model


def replay(output):
    output=Path(output).resolve()
    if any(not (ROOT/f'results/runs/{variant}/fraction_100/seed_0/checkpoint.pt').is_file() for variant in ['baseline','film']):
        raise FileNotFoundError('Policy replay needs optional baseline and FiLM weights;restore the model pack as described in docs/ARTIFACTS.md.')
    if output.is_relative_to((ROOT/'results').resolve()) or output.is_relative_to((ROOT/'assets').resolve()):
        raise ValueError('Choose a new output directory outside published results and assets')
    output.mkdir(parents=True,exist_ok=False)
    configure()
    models={}
    for variant in ['baseline','film']:
        payload=torch.load(ROOT/f'results/runs/{variant}/fraction_100/seed_0/checkpoint.pt',map_location='cpu',weights_only=True)
        model=build_model(variant);model.load_state_dict(payload['state_dict']);model.eval();models[variant]=model
    with gzip.open(ROOT/'results/qualitative_cases.jsonl.gz','rt') as stream:cases=list(map(json.loads,stream))
    checks=0;reports=[]
    for case in cases:
        env=gym.make(case['environment'],render_mode='rgb_array');obs,_=env.reset(seed=case['environment_seed'])
        total=0.
        for index,step in enumerate(case['steps']):
            with torch.inference_mode():action=int(models[case['variant']](*observation_batch([obs])).argmax(1))
            assert action==step['action']
            assert list(map(int,env.unwrapped.agent_pos))==step['position'] and int(obs['direction'])==step['direction']
            obs,reward,terminated,truncated,_=env.step(action)
            assert float(reward)==step['reward'] and bool(terminated or truncated)==(index==len(case['steps'])-1)
            total+=float(reward);checks+=1
        assert abs(total-case['return'])<1e-12 and bool(terminated and total>0)==case['success']
        final=diagnostic_state(env,obs)
        assert final==case['final_state']
        image=Image.fromarray(env.render()).convert('RGB');draw=ImageDraw.Draw(image)
        sim=env.unwrapped;tile=image.width/sim.width;color,kind=case['mission'].split()[-2:]
        for x in range(sim.width):
            for y in range(sim.height):
                obj=sim.grid.get(x,y)
                if obj and (obj.color,obj.type)==(color,kind):
                    draw.rectangle((int(x*tile+1),int(y*tile+1),int((x+1)*tile-2),int((y+1)*tile-2)),outline='#159A6C',width=3)
        filename=f'{case["variant"]}_{case["environment_seed"]}_final.png';image.save(output/filename)
        reports.append({'variant':case['variant'],'seed':case['environment_seed'],'mission':case['mission'],
                        'success':case['success'],'steps':len(case['steps']),'return':total,
                        'target_visible_steps':sum(s['target_visible'] for s in case['steps']),
                        'final_state':final,'image':filename})
        env.close()
    assert len(cases)==8 and checks==227
    write_json(output/'verification.json',{'status':'PASS','cases':reports,'actions_verified':checks,'new_performance_estimate':False})
    print('QUALITATIVE REPLAY PASS:8existingcases;227actions;allstates,rewardsandoutcomesmatch.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    replay(parser.parse_args().output)
