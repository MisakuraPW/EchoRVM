"""Plot the JD selection curve and paired readouts from sealed results."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def draw(root):
    def read(name):
        return json.loads((root/(name+'.json')).read_text())
    with (root/'metrics.csv').open(encoding='utf-8-sig') as f:
        history = list(csv.DictReader(f))
    plots = root/'plots'
    plots.mkdir(exist_ok=True)
    plt.rcParams.update({'axes.spines.right':False, 'axes.spines.top':False, 'font.size':9,
                         'axes.grid':True, 'grid.alpha':.2, 'axes.axisbelow':True})
    fig, axes = plt.subplots(1,2,figsize=(10,3.5),layout='constrained')
    epochs = [int(row['epoch']) for row in history]
    axes[0].plot(epochs,[float(r['train_loss']) for r in history],'.-',c='#147577')
    axes[0].set(xlabel='Epoch',ylabel='TRAIN soft Dice loss')
    for key,color in [('dice','#147577'),('global_dice','#7d4974')]:
        axes[1].plot(epochs,[float(r[key])*100 for r in history],'.-',color=color,label=key)
    axes[1].axhline(read('cache')['initial']['dice']*100,ls=':',color='k',label='JS1 patient')
    axes[1].axvline(read('TEST_LOCK')['JD']['epoch'],color='k',lw=.8)
    axes[1].set(xlabel='Epoch',ylabel='VAL Dice (%)')
    axes[1].legend(frameon=False)
    fig.savefig(plots/'training.png',dpi=170)
    plt.close(fig)
    fig, axes = plt.subplots(1,2,figsize=(10,4.2),layout='constrained')
    for ax,split in zip(axes,['val','test']):
        stats = read(split)['seg']
        ax.axvline(0,c='#333333',lw=.8)
        names = []
        for key in ('all','early','later','ED','ES','tail'):
            if key in stats:
                r = stats[key]
                i = len(names)
                names.append(f"{key} (n={r['patients']})")
                ax.hlines(i,*r['ci_pp'],color='#147577')
                ax.scatter(r['delta_pp'],i,color='#147577')
        ax.set_yticks(range(len(names)),names)
        ax.invert_yaxis()
        ax.set(title=split.upper(),xlabel='Patient Dice difference (pp)')
    fig.suptitle('JD minus JS1  /  paired 95% intervals  /  phases by annotated area')
    fig.savefig(plots/'paired.png',dpi=170)
    plt.close(fig)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    draw(p.parse_args().root)
