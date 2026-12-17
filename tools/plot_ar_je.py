"""Draw only sealed aggregate and VAL curves, without importing model dependencies."""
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
    lock = load('TEST_LOCK.json')
    val = load('val.json')['prefix_cohorts']
    fig,ax = plt.subplots(2,2,figsize=(11,7),layout='constrained')
    colors = dict(parent='#50565a',cumulative='#a8731b',JT='#086d7f',JE='#b23946')
    for arm in ('JT','JE'):
        with (d/(arm+'.csv')).open(encoding='utf-8-sig') as f:
            logs = list(csv.DictReader(f))
        epochs = [int(r['epoch']) for r in logs]
        for a,m in zip(ax[0],('loss','M')):
            a.plot(epochs,[float(r[m]) for r in logs],'.-',label=arm,color=colors[arm])
        ax[0,1].scatter(lock[arm]['epoch'],lock[arm]['M'],marker='*',s=110,color=colors[arm])
    for a,n in zip(ax[1],('128','192')):
        group = val[n]['all']
        times = list(range(64,int(n)+1,16))
        for k,c in colors.items():
            a.plot(times,[group[f'mae{t}'][k] for t in times],'.-',color=c,label=k)
        a.set(title=f"Matched through {n} frames (n={group['n']})",xlabel='Frames seen',xticks=times)
    ax[0,0].set(title='TRAIN patient mean L1',xlabel='Epoch')
    ax[0,1].set(title='VAL immediate MAE, frames 80 to 128',xlabel='Epoch')
    for a in ax.flat:
        a.legend(frameon=False,fontsize=8)
        a.set_ylabel('EF error (pp)')
        a.grid(axis='y',alpha=.18)
    fig.suptitle('Rolling EF | '+load('protocol.json')['source']+' | Averages use past predictions only')
    fig.savefig(d/'trajectory.png',dpi=175)


if __name__=='__main__':
    main()
