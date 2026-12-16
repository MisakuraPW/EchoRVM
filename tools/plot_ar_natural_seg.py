"""S1 validation trajectory and post-lock interval plots from aggregate JSON only."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def draw(root):
    dest = root/'plots'
    dest.mkdir(exist_ok=True)
    with (root/'S1/metrics.csv').open(encoding='utf-8-sig') as f:
        hist = list(csv.DictReader(f))
    plt.rcParams.update({'axes.spines.right':False,'axes.spines.top':False,'font.size':10,
                         'axes.grid':True,'grid.alpha':.2,'axes.axisbelow':True})
    x = [int(r['epoch']) for r in hist]
    fig,axes = plt.subplots(1,2,figsize=(10,3.8),layout='constrained')
    for ax,series in zip(axes,[[('mean','Patient mean'),('global_mean','Global')],
                               [('first64','0-63'),('later','64+'),('late128','128+')]]):
        for (key,name),color,style in zip(series,['#00645C','#BC5700','#435680'],['o-','s--','^:']):
            ax.plot(x,[100*float(r['val_dice_'+key]) for r in hist],style,label=name,color=color,ms=3)
        ax.legend(frameon=False,fontsize=9)
        ax.set(xlabel='Epoch',ylabel='Dice (%)')
    fig.suptitle('S1 natural streams  /  VAL  /  one score per annotation  /  BF16')
    fig.savefig(dest/'S1_progress.png',dpi=170)
    plt.close(fig)
    for split in ('val','test'):
        path = root/'natural'/(split+'.json')
        if not path.exists():
            continue
        stats = json.loads(path.read_text())['stats']
        groups = [('all','All'),('0_15','0-15'),('16_63','16-63'),('64_127','64-127'),
                  ('128plus','128+'),('tail','Padded final clip'),('ED','ED proxy'),('ES','ES proxy')]
        groups = [(k,label) for k,label in groups if k in stats]
        fig,ax = plt.subplots(figsize=(8,4.5),layout='constrained')
        ax.axvline(0,c='black',lw=.8)
        for i,(k,label) in enumerate(groups):
            a = stats[k]
            ax.hlines(i,*a['ci_pp'],color='#3F7E84',lw=2)
            ax.scatter(a['delta_pp'],i,c='#00645C')
        ax.set_yticks(range(len(groups)),[f"{label}  (n={stats[k]['patients']})" for k,label in groups])
        ax.invert_yaxis()
        ax.set(xlabel='Patient Dice difference (pp), S1 minus S0',
               title=f'{split.upper()}  /  natural stream, FP32   |   95% patient bootstrap intervals')
        fig.savefig(dest/('S1_'+split+'_paired.png'),dpi=170)
        plt.close(fig)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    draw(parser.parse_args().root)
