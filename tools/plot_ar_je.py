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
    if 'JA' in lock:
        colors['JA'] = '#603887'
    if 'JQ' in lock:
        colors = dict(JM='#50565a',JQ='#086d7f')
    for arm in (('JQ',) if 'JQ' in lock else ('JA',) if 'JA' in lock else ('JT','JE')):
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
    fig.suptitle('Rolling EF | JQ vs JM' if 'JQ' in lock else
                 'Rolling EF | '+load('protocol.json')['source']+' | Averages use past predictions only')
    fig.savefig(d/'trajectory.png',dpi=175)
    plt.close(fig)
    if 'JQ' in lock:
        return
    timing = load('timing.json')['train256']
    if 'unavailable' in timing:
        return
    fig,axes = plt.subplots(3,1,figsize=(10,8),layout='constrained',sharex=True)
    for k in (k for k in colors if k!='cumulative'):
        row = timing[k]
        ends = row['ends']
        med,upper = zip(*row['step_ms_p50_p95'])
        axes[0].plot(ends,med,'.-',label=k,color=colors[k])
        axes[0].plot(ends,upper,':',color=colors[k])
        axes[1].plot(ends,[b/1024 for b in row['live_bytes']],'.-',label=k,color=colors[k])
        if val['256']:
            group = val['256']['all']
            axes[2].plot(ends[3:],[group[f'mae{t}'][k] for t in ends[3:]],'.-',color=colors[k])
    axes[0].set(ylabel='Step time (ms)',title='One TRAIN stream: median (solid) and p95 (dotted), 20 repetitions')
    axes[1].set(ylabel='Persistent tensors (KiB)',title='State and readout cache only, not total GPU memory')
    axes[2].set(ylabel='EF MAE (pp)',title=f"Matched VAL only (n={val['256'].get('all',{}).get('n',0)})",
                xticks=ends,xlabel='Frames seen')
    axes[0].legend(frameon=False)
    fig.savefig(d/'duration.png',dpi=175)


if __name__=='__main__':
    main()
