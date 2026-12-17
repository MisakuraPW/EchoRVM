"""Plot the sealed JV development trajectory and gate decomposition (never TEST)."""
import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def table(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def plot(folder):
    ref = json.loads((folder/'protocol.json').read_text())['ref']
    rows = table(folder/'metrics.csv')
    x = [int(r['epoch']) for r in rows]
    best = x[int(np.argmin([float(r['score']) for r in rows]))]
    fig,axes = plt.subplots(2,2,figsize=(10,6.5),layout='constrained')
    for ax,(key,title,scale) in zip(axes.flat,[
            ('instant','EF MAE, reads 2-5 (pp)',1),('dice_mean','Patient Dice (%)',100),
            ('score','Worst normalized deficit',1)]):
        ax.plot(x,[scale*float(r[key]) for r in rows],marker='o',color='#006D77')
        ax.axvline(best,ls=':',color='gray',label='VAL lock')
        ax.axhline(scale*ref.get(key,0),color='#C65911',ls='--',label='JE / JOD')
        ax.set(title=title,xlabel='Epoch',xticks=x)
        ax.legend(fontsize=8)
    ax = axes[1,1]
    if (folder/'val_gate.csv').exists():
        data = table(folder/'val_gate.csv')
        means = [np.mean([float(r[k]) for r in data]) for k in ('vt','vs','vi')]
        ax.bar(['Time','Space','Interaction'],means,color=['#006D77','#CC7722','#455A64'])
        ax.set_title(f'Gate variance, {len(data):,} noninitial clips')
    else:
        ax.plot(x,[float(r['train_loss']) for r in rows],marker='o')
        ax.set(title='Training loss',xlabel='Epoch')
    fig.suptitle('JV | EchoNet-Dynamic development trajectory')
    fig.savefig(folder/'jv_process.png',dpi=175)
    plt.close(fig)


if __name__=='__main__':
    plot(Path(sys.argv[1]))
