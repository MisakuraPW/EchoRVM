"""JS1: development curves and locked timing; no per-patient TEST inputs."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def draw(root, arm='JS1'):
    folder = root/'joint_stream'
    dest = root/'plots'
    dest.mkdir(exist_ok=True)
    anchor = json.loads((folder/'protocol.json').read_text())['config']['stages'][0]['anchor']
    with (root/arm/'metrics.csv').open(encoding='utf-8-sig') as f:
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
        ax.plot(t,y,'o-',color='#117b79',ms=3,label=arm)
        ax.set(title=title,xlabel='Epoch')
    axes[-1].legend(frameon=False)
    fig.suptitle(arm+'  /  VAL  /  same natural trajectory, one checkpoint for both tasks')
    fig.savefig(dest/(arm+'_progress.png'),dpi=170)
    plt.close(fig)
    if not (folder/'timing.json').exists():
        return
    data = json.loads((folder/'timing.json').read_text())
    fig,axes = plt.subplots(1,2,figsize=(8,3.5),layout='constrained')
    for ax,keys,labels in [(axes[0],['first_clip_ms','first_ef_step_ms','update_ms'],['1-16','49-64','80+']),
                           (axes[1],['through_first_ef_ms','all_ms'],['1-64','1-128'])]:
        for i,(key,label,color) in enumerate([('two','Two models','#526076'),('shared',arm,'#117b79')]):
            p,q = np.array([data[key][k] for k in keys]).T
            x = np.arange(len(keys))+.35*(i-.5)
            ax.bar(x,p,width=.33,color=color,label=label)
            ax.vlines(x,p,q,color='black')
            ax.scatter(x,q,marker='_',c='black')
        ax.set_xticks(np.arange(len(keys)),labels)
        ax.set(ylabel='Latency (ms)',xlabel='Frame interval')
    axes[0].legend(frameon=False)
    fig.suptitle('FP32  /  B=1  /  full masks and mature EF  /  median and p95')
    fig.savefig(dest/(arm+'_timing.png'),dpi=170)
    plt.close(fig)
    sensitivity = root/'sensitivity'
    if arm=='JO' and (sensitivity/'DONE.json').exists():
        fig,axes = plt.subplots(2,2,figsize=(10,6),layout='constrained')
        for i,split in enumerate(('val','test')):
            stats = json.loads((sensitivity/(split+'.json')).read_text())
            for j,(task,key,metric) in enumerate([('ef','output_change','absolute EF difference (pp)'),
                                                 ('seg','abs_dice_change','absolute Dice change (pp)')]):
                r = stats[task]['metrics'][key]
                ax = axes[j,i]
                scale = 100 if task=='seg' else 1
                ax.bar(['JS1','JO'],[r['JS1']*scale,r['JO']*scale],color=['#666b87','#147577'])
                ax.set(title=f"{split.upper()} n={stats[task+'_n']}",ylabel=metric)
        fig.suptitle('Origins 0 and 7 / matched patients, different observed frames')
        fig.savefig(dest/'JO_sensitivity.png',dpi=170)
        plt.close(fig)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--arm',choices=['JS1','JO'],default='JS1')
    args = parser.parse_args()
    draw(args.root,args.arm)
