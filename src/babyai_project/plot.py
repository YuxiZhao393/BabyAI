"""Export publication-style figures from the released raw-result summaries."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
import numpy as np

from .common import ROOT

METHODS = [('baseline','Baseline','#687480'),('film','FiLM','#0072B2'),
           ('spatial_attention','Spatial attention','#C05A2A')]


def read(path):
    with Path(path).open() as stream:return list(csv.DictReader(stream))


def values(rows, variant, env='s6n3', fraction=1., key='success_rate'):
    group=sorted([r for r in rows if r['variant']==variant and r['env']==env and float(r['fraction'])==fraction],key=lambda r:int(r['seed']))
    assert len(group)==3,(variant,env,fraction)
    return np.array([float(r[key]) for r in group])


def save(fig, output, stem):
    for ext in ('svg','png'):
        path=output/f'{stem}.{ext}'
        fig.savefig(path,dpi=300,bbox_inches='tight',pad_inches=.10)
        if ext=='svg':
            path.write_text('\n'.join(line.rstrip() for line in path.read_text().splitlines())+'\n')
    plt.close(fig)


def make_figures(tables, runs, output):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    rows=read(Path(tables)/'per_run.csv')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.labelsize':11,'axes.titlesize':12,
        'axes.spines.top':False,'axes.spines.right':False,'axes.axisbelow':True,'axes.linewidth':.8,
        'grid.color':'#DDE4EC','grid.linewidth':.6,'legend.frameon':False,'svg.fonttype':'none','pdf.fonttype':42})
    fig,axes=plt.subplots(1,2,figsize=(9.6,3.8),sharey=True,layout='constrained')
    for ax,env,title in zip(axes,('s6n3','s7n4'),('S6N3 · main task','S7N4 · zero-shot transfer')):
        for index,(variant,label,color) in enumerate(METHODS):
            z=100*values(rows,variant,env)
            ax.errorbar(index,z.mean(),yerr=z.std(ddof=1),fmt='s',color=color,capsize=4,ms=7,lw=1.5)
            ax.scatter(index+np.array([-.11,0,.11]),z,color=color,s=22,alpha=.7)
            ax.text(index,z.mean()+z.std(ddof=1)+4,f'{z.mean():.2f}',ha='center',color=color,weight='bold')
        ax.set(xticks=range(3),xticklabels=['Baseline','FiLM','Spatial\nattention'],ylim=(0,100),yticks=range(0,101,20),title=title,xlim=(-.5,2.5))
        ax.grid(axis='y')
    axes[0].set_ylabel('Episode success (%)')
    fig.supxlabel('Squares: mean · circles: 3 training initializations · bars: sample SD',fontsize=9)
    save(fig,output,'main_results')
    fig,axes=plt.subplots(1,2,figsize=(9.6,3.7),sharey=True,layout='constrained')
    for ax,env,title in zip(axes,('s6n3','s7n4'),('S6N3','S7N4 · zero-shot transfer')):
        for variant,label,color in (METHODS[0],METHODS[2]):
            z=100*np.array([values(rows,variant,env,fraction) for fraction in (.2,.5,1.)])
            ax.errorbar([800,2000,4000],z.mean(1),yerr=z.std(1,ddof=1),label=label,color=color,
                        marker='o' if variant=='baseline' else 's',capsize=3,lw=1.5)
        ax.set(xlabel='Training demonstrations (episodes)',xticks=[800,2000,4000],ylim=(0,100),title=title)
        ax.grid(axis='y')
    axes[0].set_ylabel('Episode success (%)');axes[0].legend(loc='lower right',fontsize=9)
    fig.supxlabel('Nested subsets · same V2 lists · mean ± sample SD across 3 initializations',fontsize=9)
    save(fig,output,'data_efficiency')
    fig,axes=plt.subplots(1,3,figsize=(11,3.4),sharey=True,layout='constrained')
    seed_colors=['#0072B2','#D55E00','#009E73']
    for ax,(variant,label,_) in zip(axes,METHODS):
        for seed,color in enumerate(seed_colors):
            history=read(Path(runs)/variant/'fraction_100'/f'seed_{seed}'/'history.csv')
            epochs=[int(r['epoch']) for r in history]
            ax.plot(epochs,[float(r['train_loss']) for r in history],color=color,lw=1.3,label=f'Init {seed}')
            ax.plot(epochs,[float(r['validation_loss']) for r in history],color=color,lw=1.3,ls='--')
        ax.set(title=label,xlabel='Epoch',xlim=(1,30));ax.grid(axis='y');ax.legend(fontsize=8)
    axes[0].set_ylabel('Action cross-entropy loss')
    fig.supxlabel('Solid: training · dashed: validation · curves end at actual stopping epochs',fontsize=9)
    save(fig,output,'learning_curves')
    mission=read(Path(tables)/'mission_breakdown.csv')
    colors=['red','green','blue','purple','yellow','grey'];objects=['ball','box','key']
    fig,axes=plt.subplots(2,2,figsize=(9.5,6.8),layout='constrained')
    for ax,(env,variant,title) in zip(axes.ravel(),[(e,v,l) for e in ['s6n3','s7n4'] for v,l in [('film','FiLM'),('spatial_attention','Spatial attention')]]):
        matrix=np.empty((6,3));counts=np.zeros((6,3),dtype=int)
        for i,color in enumerate(colors):
            for j,kind in enumerate(objects):
                a=sorted([r for r in mission if (r['variant'],r['env'],r['color'],r['object'])==(variant,env,color,kind)],key=lambda r:int(r['seed']))
                b=sorted([r for r in mission if (r['variant'],r['env'],r['color'],r['object'])==('baseline',env,color,kind)],key=lambda r:int(r['seed']))
                assert len(a)==len(b)==3
                matrix[i,j]=100*np.mean([float(x['success_rate'])-float(y['success_rate']) for x,y in zip(a,b)])
                counts[i,j]=int(a[0]['episodes'])
        image=ax.imshow(matrix,cmap='RdBu',norm=TwoSlopeNorm(0,-50,50),aspect='auto')
        for i in range(6):
            for j in range(3):ax.text(j,i,f'{matrix[i,j]:+.1f}\nn={counts[i,j]}',ha='center',va='center',fontsize=8,color='white' if abs(matrix[i,j])>30 else '#182A3B')
        ax.set(xticks=range(3),xticklabels=objects,yticks=range(6),yticklabels=colors,title=f'{env.upper()} · {title} − baseline')
    fig.colorbar(image,ax=axes.ravel().tolist(),label='Success difference (percentage points)',shrink=.85)
    fig.supxlabel('n: distinct layouts in each cell per initialization · differences averaged over 3 initializations',fontsize=9)
    save(fig,output,'mission_breakdown')
    print('Exported4figure sets as SVG and300dpi PNG:',output)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tables',type=Path,default=ROOT/'results/tables')
    parser.add_argument('--runs-root',type=Path,default=ROOT/'results/runs')
    parser.add_argument('--output',type=Path,default=ROOT/'runs/figures')
    args=parser.parse_args();make_figures(args.tables,args.runs_root,args.output)
