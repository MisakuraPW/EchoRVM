"""Training dynamics and patient-level J6 minus JD differences."""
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
    read = lambda k:json.loads((root/(k+'.json')).read_text())
    with (root/'metrics.csv').open(encoding='utf-8-sig') as f:
        history = list(csv.DictReader(f))
    get = lambda key:[float(r[key]) for r in history]
    plt.rcParams.update({'axes.spines.right':False,'axes.spines.top':False,'font.size':9,
                         'axes.grid':True,'grid.alpha':.2,'axes.axisbelow':True})
    fig, axes = plt.subplots(1,3,figsize=(11,3.5),layout='constrained')
    for ax,key,label in zip(axes,['train_loss','alpha','dice'],
                            ['TRAIN soft Dice loss','Mid-layer coefficient','VAL patient Dice']):
        ax.plot(get('epoch'),get(key),'.-',color='#147577')
        ax.axvline(read('TEST_LOCK')['J6']['epoch'],lw=.8,color='k')
        ax.set(xlabel='Epoch',ylabel=label)
    axes[2].axhline(read('protocol')['jd_val']['dice_mean'],ls=':',color='k',label='JD')
    axes[2].legend(frameon=False)
    fig.savefig(out/'training.png',dpi=170)
    plt.close(fig)
    fig, axes = plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for ax,split in zip(axes,['val','test']):
        stats = read(split)['seg_vs_JD']
        names = []
        ax.axvline(0,color='k',lw=.8)
        for key in ('all','early','later','ED','ES','tail'):
            if key in stats:
                r = stats[key]
                ax.hlines(len(names),*r['ci_pp'],color='#147577')
                ax.scatter(r['delta_pp'],len(names),color='#147577')
                names.append(f"{key} (n={r['patients']})")
        ax.set_yticks(range(len(names)),names)
        ax.invert_yaxis()
        ax.set(title=split.upper(),xlabel='Patient Dice change (pp)')
    fig.suptitle('J6 minus JD / paired 95% intervals / phases by annotated area')
    fig.savefig(out/'paired.png',dpi=170)
    plt.close(fig)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    draw(p.parse_args().root)
