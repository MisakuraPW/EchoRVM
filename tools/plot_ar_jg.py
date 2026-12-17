"""Read-only JG curves from aggregate files."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def draw(root):
    out = root/'plots'
    out.mkdir(exist_ok=True)
    read = lambda k: json.loads((root/(k+'.json')).read_text())
    with (root/'metrics.csv').open(encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    get = lambda k:[float(r[k]) for r in rows]
    plt.rcParams.update({'axes.spines.right':False,'axes.spines.top':False,'font.size':9,
                         'axes.grid':True,'grid.alpha':.2,'axes.axisbelow':True})
    fig, axes = plt.subplots(1,2,figsize=(10,3.5),layout='constrained')
    axes[0].plot(get('epoch'),get('train_loss'),'.-',color='#147577')
    axes[0].set(xlabel='Epoch', ylabel='TRAIN patient MAE (pp)')
    axes[1].plot(get('epoch'),get('instant'),'.-',color='#147577',label='JG')
    axes[1].axhline(read('baseline')['val']['instant'],color='#666666',ls=':',label='Parent')
    axes[1].axvline(read('TEST_LOCK')['JG']['epoch'],color='black',lw=.8)
    axes[1].set(xlabel='Epoch',ylabel='VAL instantaneous MAE reads 2-5 (pp)')
    axes[1].legend(frameon=False)
    fig.savefig(out/'training.png',dpi=170)
    plt.close(fig)
    fig, axes = plt.subplots(2,2,figsize=(10,6.5),layout='constrained')
    for i,split in enumerate(['val','test']):
        groups = read(split)['groups']
        x = range(64,129,16)
        for key,color in [('parent','#666666'),('JG','#147577')]:
            axes[0,i].plot(x,[groups['all'][f'mae_{t}'][key] for t in x],'.-',color=color,label=key)
        axes[0,i].set(xticks=list(x),title=split.upper(),xlabel='Real frames',ylabel='EF MAE (pp)')
        axes[0,i].legend(frameon=False)
        ax = axes[1,i]
        ax.axvline(0,lw=.9,color='black')
        for j,(k,group) in enumerate(groups.items()):
            r = group['instant']
            ax.hlines(j,r['lo'],r['hi'],color='#147577')
            ax.scatter(r['delta'],j,color='#147577')
        ax.set_yticks(range(len(groups)),[f"{k} (n={v['n']})" for k,v in groups.items()])
        ax.invert_yaxis()
        ax.set(xlabel='Instantaneous MAE, JG minus parent (pp), paired 95% CI')
    fig.savefig(out/'readouts.png',dpi=170)
    plt.close(fig)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    draw(p.parse_args().root)
