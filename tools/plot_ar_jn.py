"""VAL only. Later human tracing time is a retrospective stratum, not a beat count."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def strata(jn,jr):
    ef = pd.read_csv(jn/'val_ef.csv',dtype={'case':str})
    seg = pd.read_csv(jr/'val_seg.csv',dtype={'case':str})
    ef = ef[(ef.nframes>=128)&(ef.end<=128)].copy()
    assert not seg.duplicated(['case','f']).any()
    assert not ef.duplicated(['case','end']).any()
    assert set(ef.end)==set(range(64,129,16)) and ef.groupby('case').size().eq(5).all()
    late = seg.groupby('case').f.agg(['max','size'])
    ef = ef.join(late,on='case')
    assert ef['size'].eq(2).all()
    ef['later_trace'] = pd.cut(ef['max'],[-1,63,127,np.inf],labels=['0-63','64-127','128+'])
    for name in ['JR','JN']:
        ef[name] = (ef[name]-ef.target).abs()
    out = ef.groupby(['later_trace','end'],observed=True).agg(n=('case','size'),JR=('JR','mean'),
                                                              JN=('JN','mean')).reset_index()
    assert out.n.tolist()==[316]*5+[620]*5+[195]*5
    return out


def plot(jn,jr):
    table = strata(jn,jr)
    table.to_csv(jn/'trace_timing_val.csv',index=False)
    history = pd.read_csv(jn/'JN.csv')
    mass = pd.read_csv(jn/'mass.csv')
    fig,axes = plt.subplots(2,3,figsize=(12,6.8),layout='constrained')
    colors = {'JR':'#00776C','JN':'#B6482A'}
    a,b,c = axes[0]
    a.plot(history.epoch,history.M,'.-',color=colors['JN'])
    a.axvline(history.loc[history.M.idxmin(),'epoch'],ls=':',color='0.4')
    a.set(title='Selection MAE (80 to 128)',ylabel='MAE (pp)',xlabel='Epoch')
    b.plot(history.epoch,history.rho,'.-',color=colors['JN'])
    b.set(title='Learned redundancy',ylabel='rho',xlabel='Epoch')
    for k,col in colors.items():
        q = mass[(mass.arm==k)&(mass.end<=256)]
        c.plot(q.end,100*q['mean'],'.-',color=col,label=k)
    c.set(title='Retired attention share',ylabel='Mean (%)',xlabel='Arrived frames')
    c.legend(frameon=False)
    for ax,(group,q) in zip(axes[1],table.groupby('later_trace',observed=True)):
        for k,col in colors.items():
            ax.plot(q.end,q[k],color=col,marker='o' if k=='JR' else 'x',ls='-' if k=='JR' else '--',label=k)
        ax.set(title=f'Later tracing: {group}  (n={q.n.iloc[0]})',xlabel='Arrived frames',ylabel='MAE (pp)',
               xticks=q.end,ylim=(3.30,4.55))
    for ax in axes.flat:
        ax.spines[['right','top']].set_visible(False)
        ax.grid(axis='y',alpha=.2)
    fig.suptitle('EchoNet-Dynamic VAL   |   Timing of annotations is retrospective, not a beat count',fontsize=14)
    fig.savefig(jn/'jn_val.png',dpi=160)
    plt.close(fig)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('jn',type=Path)
    parser.add_argument('jr',type=Path)
    a = parser.parse_args()
    plot(a.jn,a.jr)
