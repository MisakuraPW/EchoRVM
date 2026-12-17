"""Plot cached T2 statistics and the first opaque validation example only."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def draw(root):
    plots = root/'plots'
    plots.mkdir(exist_ok=True)
    read = lambda key:json.loads((root/(key+'.json')).read_text())
    with (root/'metrics.csv').open(encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    get = lambda k:np.array([float(r[k]) for r in rows])
    plt.rcParams.update({'axes.spines.right':False,'axes.spines.top':False,'font.size':9,
                         'axes.grid':True,'grid.alpha':.2,'axes.axisbelow':True})
    fig,axes = plt.subplots(1,2,figsize=(9,3.5),layout='constrained')
    axes[0].plot(get('epoch'),get('train_loss'),'o-',c='#147577')
    axes[0].set(xlabel='Epoch',ylabel='TRAIN soft Dice loss')
    for k,color in [('dice','#147577'),('global_dice','#7d4974')]:
        axes[1].plot(get('epoch'),get(k)*100,'o-',color=color,label=k)
    axes[1].axvline(read('TEST_LOCK')['T2']['epoch'],c='black',lw=.8)
    axes[1].set(xlabel='Epoch',ylabel='VAL Dice (%)')
    axes[1].legend(frameon=False)
    fig.savefig(plots/'training.png',dpi=170)
    plt.close(fig)
    fig,axes = plt.subplots(1,2,figsize=(10,4.3),layout='constrained')
    for ax,split in zip(axes,['val','test']):
        data = read(split)['stats']
        ax.axvline(0,c='#333333',lw=.8)
        labels = []
        for key in ('all','offset0','offset1','ED','ES','early','later','tail'):
            if key not in data:
                continue
            r = data[key]
            i = len(labels)
            labels.append(f"{key} (n={r['patients']})")
            ax.hlines(i,*r['ci_pp'],color='#287c76')
            ax.scatter(r['delta_pp'],i,color='#147577')
        ax.set_yticks(range(len(labels)),labels)
        ax.invert_yaxis()
        ax.set(title=split.upper(),xlabel='Patient Dice difference (pp)')
    fig.suptitle('T2 minus repeat  /  paired 95% intervals  /  ED, ES by annotated area')
    fig.savefig(plots/'paired.png',dpi=170)
    plt.close(fig)
    with (root/'val_panel.csv').open(encoding='utf-8-sig') as f:
        panel = list(csv.DictReader(f))
    example = [r for r in panel if r['case']==panel[0]['case']]
    fig,ax = plt.subplots(figsize=(9,3.3),layout='constrained')
    ax.plot(np.repeat([int(r['repeat_area']) for r in example],2),color='#676a7f',label='Repeat')
    ax.plot([int(r[k]) for r in example for k in ('even_area','odd_area')],color='#147577',label='T2')
    ax.set(title='VAL  /  first prespecified example  /  predicted area, not ground truth',
           xlabel='Real frame',ylabel='LV foreground pixels')
    ax.legend(frameon=False)
    fig.savefig(plots/'area.png',dpi=170)
    plt.close(fig)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    draw(parser.parse_args().root)
