"""JX training and fixed-cohort VAL trajectories."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    p = argparse.ArgumentParser()
    p.add_argument('directory',type=Path)
    d = p.parse_args().directory
    load = lambda f:json.loads((d/f).read_text(encoding='utf-8'))
    with (d/'metrics.csv').open(encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    epoch = [int(r['epoch']) for r in rows]
    fig,axes = plt.subplots(2,2,figsize=(10,7),layout='constrained')
    for ax,m,title in zip(axes[0],['train_loss','instant'],['TRAIN patient L1','VAL updates 80 to 128']):
        ax.plot(epoch,[float(r[m]) for r in rows],'.-',color='#137477')
        ax.axvline(load('TEST_LOCK.json')['JX']['epoch'],ls=':',color='#404040')
        ax.set(title=title,xlabel='Epoch')
    cohorts = load('val.json')['prefix_cohorts']
    for ax,n in zip(axes[1],(128,192)):
        stats = cohorts[str(n)]['all']
        for k,label,color in [('parent',load('protocol.json')['source'],'#50555a'),('JX','JX','#137477')]:
            t = list(range(64,n+1,16))
            ax.plot(t,[stats['mae'+str(i)][k] for i in t],'.-',label=label,color=color)
        ax.set(title=f"Matched VAL through {n} frames (n={stats['n']})",xlabel='Frames observed',xticks=t)
        ax.legend(frameon=False)
    for ax in axes.flat:
        ax.grid(axis='y',alpha=.18)
        ax.set_ylabel('EF error (pp)')
    fig.savefig(d/'trajectory.png',dpi=175)


if __name__=='__main__':
    main()
