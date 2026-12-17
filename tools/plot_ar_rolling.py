"""Local progress plots. No TEST input; no checkpoint or image needed."""
import argparse
import csv
from pathlib import Path
import sys
import json
import hashlib

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools.ar_rolling_stats import compare_rows, read_table, timings


def save(fig,dest):
    fig.savefig(dest,dpi=165,bbox_inches='tight',facecolor='white')
    plt.close(fig)


def locked(directory,arm,split):
    """Use only the existing aggregate intervals, never a held-out label table."""
    stem = directory/'rolling'/split
    if not stem.is_dir() and split=='val':
        stem = directory/'val'
    filename = stem/(arm+'_continuous_minus_reset.csv')
    if not filename.exists():
        return
    with filename.open(encoding='utf-8-sig') as f:
        rows = {(int(r['horizon']),r['metric']):r for r in csv.DictReader(f) if r['group']=='all'}
    fig,axes = plt.subplots(2,3,sharey='row',figsize=(12,6),layout='constrained')
    for j,h in enumerate((128,192,256)):
        times = list(range(64,h+1,16))
        if (h,'read_64_mae') not in rows:
            for ax in axes[:,j]:
                ax.set_axis_off()
            continue
        points = [rows[h,f'read_{t}_mae'] for t in times]
        series = lambda key: np.array([float(r[key]) for r in points])
        top,bottom = axes[:,j]
        top.plot(times,series('right'),'s--',ms=4,color='#565D70',label='Reset W64')
        top.plot(times,series('left'),'o-',ms=4,color='#007979',label='Continuous')
        top.set_title(f"{h}+ frames  |  n = {points[0]['n']}")
        bottom.axhline(0,color='#333333',lw=.9)
        bottom.vlines(times,series('lo'),series('hi'),color='#3F7E84',lw=2)
        bottom.scatter(times,series('delta'),color='#005D63',s=23)
        bottom.set_xlabel('Real frames received')
        for ax in axes[:,j]:
            ax.set_xticks(times[::1 if j==0 else 2])
        if j==0:
            top.legend(frameon=False)
            top.set_ylabel('Instantaneous MAE (pp)')
            bottom.set_ylabel('Continuous minus reset (pp)')
    fig.suptitle(f'{arm}  /  {split.upper()}  /  FP32    Same weights and patients within each column'
                 '\nPatient-paired 95% percentile intervals, 5,000 resamples; lower favors continuous')
    out = directory/'plots'
    out.mkdir(exist_ok=True)
    save(fig,out/(arm+'_'+split+'_locked.png'))


def early_groups(source,dest,split):
    items = []
    age = source/'age'/split/'report.json'
    if age.exists():
        items.append(('B1 age vs B1',json.loads(age.read_text())['B1']['change']))
    result = source/'rolling'/split/'summary.json'
    if result.exists():
        info = json.loads(result.read_text())
        if 'early_contrasts' in info:
            items.append(('E2 vs B1',info['early_contrasts']['vs_B1']))
    if not items:
        return
    fig,axes = plt.subplots(1,len(items),squeeze=False,figsize=(5*len(items),3.8),layout='constrained')
    for ax,(title,data) in zip(axes[0],items):
        keys = ['all','under40','40to50','under50','50plus']
        labels = ['All','<40','40 to <50','<50','50+']
        ax.axvline(0,lw=.85,color='black')
        for j,(t,c) in enumerate([('mae32','#007979'),('mae48','#B95019')]):
            for i,k in enumerate(keys):
                d = data[k][t]
                y = i+(j-.5)*.27
                ax.hlines(y,d['lo'],d['hi'],color=c)
                ax.scatter(d['delta'],y,color=c,s=18,label=t[-2:]+' frames' if not i else None)
        ax.set_yticks(range(len(keys)),[f"{label} (n={data[k]['n']})" for k,label in zip(keys,labels)])
        ax.invert_yaxis()
        ax.set(title=title,xlabel='MAE difference (pp); lower is better')
        ax.legend(frameon=False,fontsize=8)
    fig.suptitle(f'{split.upper()} / paired patients, 95% bootstrap intervals')
    save(fig,dest/('early_'+split+'_groups.png'))


def draw(source,arm='B1',parent=None):
    src = (parent or source)/'A/AR'
    for name,stamp in json.loads((src/'DONE.json').read_text()).items():
        if hashlib.sha256((src/name).read_bytes()).hexdigest()!=stamp:
            raise ValueError(name)
    rows = read_table(src)
    report = compare_rows(rows,rows)
    stats = timings(json.loads((src/'timing.json').read_text()))
    dest = source/'plots'
    dest.mkdir(exist_ok=True)
    with (dest/'A_pairs.csv').open('w',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(report[0]))
        w.writeheader()
        w.writerows(report)
    (dest/'A_timing.json').write_text(json.dumps(stats,indent=2))
    plt.rcParams.update({'axes.spines.right':False,'axes.spines.top':False,'font.size':10,
                         'axes.grid':True,'grid.alpha':.22,'axes.axisbelow':True})
    fig,axes = plt.subplots(2,3,figsize=(12,6),layout='constrained',sharey='row')
    for col,h in enumerate((128,192,256)):
        sub = {r['metric']:r for r in report if r['horizon']==h and r['group']=='all'}
        ends = list(range(64,h+1,16))
        for j,metric in enumerate(('mae','bias')):
            ax = axes[j,col]
            for key,color,style,name in [('right','#565D70','s--','Reset W64'),('left','#007979','o-','Continuous')]:
                ax.plot(ends,[sub[f'read_{t}_{metric}'][key] for t in ends],style,color=color,label=name,ms=4)
            ax.set_xticks(ends[::1 if col==0 else 2])
            if j:
                ax.axhline(0,color='black',lw=.7)
                ax.set_xlabel('Real frames received')
            else:
                ax.set_title(f"{h}+ frames  |  n = {sub['mean5_mae']['n']}")
            if col==0:
                ax.set_ylabel(('MAE (pp)','Signed bias (pp)')[j])
        if not col:
            axes[0,col].legend(frameon=False)
    fig.suptitle('A-R FT21  /  VAL    Same endpoint and C0 window, different state history',weight='bold')
    save(fig,dest/'A_drift.png')
    for split in ('val','test'):
        locked(source,arm,split)
        early_groups(source,dest,split)
    path = source/arm/'metrics.csv'
    if not path.exists():
        return
    with path.open(encoding='utf-8-sig') as f:
        hist = list(csv.DictReader(f))
    if not hist:
        return
    fig,axes = plt.subplots(1,3,figsize=(12,3.6),layout='constrained')
    epochs = [int(r['epoch']) for r in hist]
    val = np.array([float(r['val_mae_pp']) for r in hist])
    early = arm in ('E1','E2')
    score = np.array([float(r['val_selection_score']) for r in hist]) if early else val
    i = score.argmin()
    axes[0].plot(epochs,val,'o-',ms=3,color='#007979',label=arm+' five-read mean')
    axes[0].plot(epochs,[float(r['val_mae_128']) for r in hist],'s--',ms=3,color='#B95019',label=arm+' last')
    if early:
        axes[0].plot(epochs,score,'^-',ms=3,color='#4C597B',label='Selection score')
        axes[0].plot(epochs,[float(r['val_mae_32']) for r in hist],'d:',ms=3,color='#922A59',label='32 frames')
    axes[0].axvline(epochs[i],color='black',lw=.8)
    axes[0].set(xlabel='Epoch',ylabel='VAL MAE (pp)',title=f'Best through epoch {epochs[-1]}: {epochs[i]}')
    axes[0].legend(frameon=False,fontsize=9)
    ends = [64,80,96,112,128]
    sub = {r['metric']:r for r in report if r['horizon']==128 and r['group']=='all'}
    for ax,key in zip(axes[1:],('mae','bias')):
        ax.plot(ends,[sub[f'read_{t}_{key}']['left'] for t in ends],'s--',color='#565D70',label='FT21 FP32')
        ax.plot(ends,[float(hist[i][f'val_{key}_{t}']) for t in ends],'o-',color='#007979',label=arm+' BF16')
        if early:
            ends_extended = [32,48]+ends
            ax.plot(ends_extended[:3],[float(hist[i][f'val_{key}_{t}']) for t in ends_extended[:3]],'o-',color='#007979')
            ax.set_xticks(ends_extended)
        ax.set(xticks=ends_extended if early else ends,xlabel='Real frames received',ylabel=key.upper()+' (pp)',title='Continuous / VAL n=1,131')
        ax.legend(frameon=False,fontsize=9)
    fig.suptitle('Development only   |   provisional precision mismatch until locked FP32 replay')
    save(fig,dest/(arm+'_progress.png'))
    if early:
        for split in ('val','test'):
            path = source/'rolling'/split/arm/'prefix_pairs.csv'
            if not path.exists():
                continue
            with path.open(encoding='utf-8-sig') as f:
                points = [r for r in csv.DictReader(f) if r['measure']=='mae' and r['group']=='all']
            fig,axes = plt.subplots(1,2,figsize=(8,3.7),layout='constrained')
            t = [int(r['end']) for r in points]
            values = lambda k: [float(r[k]) for r in points]
            axes[0].plot(t,values('parent'),'s--',color='#565D70',label='Parent, direct prefix')
            axes[0].plot(t,values(arm),'o-',color='#007979',label=arm)
            axes[0].legend(frameon=False)
            axes[0].set_ylabel('EF MAE (pp)')
            axes[1].axhline(0,color='#333333',lw=.8)
            axes[1].vlines(t,values('lo'),values('hi'),lw=2,color='#3F7E84')
            axes[1].scatter(t,values('delta'),color='#005D63')
            axes[1].set_ylabel(arm+' minus parent (pp)')
            for ax in axes:
                ax.set(xticks=t,xlabel='Real frames received')
            fig.suptitle(f"Prefix EF  /  {split.upper()}  /  n = {points[0]['n']}   |   paired 95% bootstrap intervals")
            save(fig,dest/(arm+'_'+split+'_prefix.png'))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('result',type=Path)
    p.add_argument('--arm',choices=['B1','B2','B2Q','E1','E2'],default='B1')
    p.add_argument('--parent',type=Path)
    args = p.parse_args()
    draw(args.result,args.arm,args.parent)
