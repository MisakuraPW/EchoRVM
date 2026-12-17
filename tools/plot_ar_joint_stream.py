"""JS1: development curves and locked timing; no per-patient TEST inputs."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def draw(root):
    folder = root/'joint_stream'
    dest = root/'plots'
    dest.mkdir(exist_ok=True)
    anchor = json.loads((folder/'protocol.json').read_text())['config']['stages'][0]['anchor']
    with (root/'JS1/metrics.csv').open(encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    values = lambda k:np.array([float(r[k]) for r in rows])
    t = values('epoch')
    plt.rcParams.update({'axes.spines.right':False,'axes.spines.top':False,'font.size':9,
                         'axes.grid':True,'grid.alpha':.2,'axes.axisbelow':True})
    fig,axes = plt.subplots(1,3,figsize=(12,3.7),layout='constrained')
    for ax,k,title,ref,limit,scale in zip(axes,['instant','dice_mean','joint_score'],
            ['EF instantaneous reads 2-5 (pp)','Patient Dice (%)','Worst normalized cost J'],
            [anchor['instant'],anchor['dice']*100,0],[.05,-.10,1],[1,100,1]):
        y = values('val_'+k)*scale
        ax.axhline(ref,color='#4e4f5d',label='Reference')
        ax.axhline(ref+limit,color='#b54822',ls='--',label='Tolerance')
        ax.axvline(t[values('val_joint_score').argmin()],color='black',lw=.8)
        ax.plot(t,y,'o-',color='#117b79',ms=3,label='JS1')
        ax.set(title=title,xlabel='Epoch')
    axes[-1].legend(frameon=False)
    fig.suptitle('JS1  /  VAL  /  same natural trajectory, one checkpoint for both tasks')
    fig.savefig(dest/'JS1_progress.png',dpi=170)
    plt.close(fig)
    if not (folder/'timing.json').exists():
        return
    data = json.loads((folder/'timing.json').read_text())
    fig,axes = plt.subplots(1,2,figsize=(8,3.5),layout='constrained')
    for ax,keys,labels in [(axes[0],['first_clip_ms','first_ef_step_ms','update_ms'],['1-16','49-64','80+']),
                           (axes[1],['through_first_ef_ms','all_ms'],['1-64','1-128'])]:
        for i,(key,label,color) in enumerate([('two','Two models','#526076'),('shared','JS1','#117b79')]):
            p,q = np.array([data[key][k] for k in keys]).T
            x = np.arange(len(keys))+.35*(i-.5)
            ax.bar(x,p,width=.33,color=color,label=label)
            ax.vlines(x,p,q,color='black')
            ax.scatter(x,q,marker='_',c='black')
        ax.set_xticks(np.arange(len(keys)),labels)
        ax.set(ylabel='Latency (ms)',xlabel='Frame interval')
    axes[0].legend(frameon=False)
    fig.suptitle('FP32  /  B=1  /  full masks and mature EF  /  median and p95')
    fig.savefig(dest/'JS1_timing.png',dpi=170)
    plt.close(fig)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    draw(parser.parse_args().root)
