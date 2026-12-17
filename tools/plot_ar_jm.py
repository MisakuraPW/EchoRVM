"""Plot VAL deployment results without opening held-out labels."""
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def plot(root):
    val = json.loads((root/'val.json').read_text())
    perf = json.loads((root/'timing.json').read_text())
    fig,(ax,bx) = plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for end,color in [(128,'#006D77'),(192,'#C65911')]:
        group = val['prefix_cohorts'][str(end)]['all']
        t = list(range(64,end+1,16))
        ax.plot(t,[group[f'mae{i}'] for i in t],marker='o',color=color,label=f"{end}+ frames, n={group['n']}")
    ax.set(xlabel='Real frames',ylabel='Instantaneous EF MAE (pp)',title='VAL: fixed cohorts')
    ax.legend()
    for k,color in [('dual','#8D9091'),('JE','#C65911'),('JM','#006D77')]:
        row = perf['256'][k]
        bx.plot(row['ends'],[v[0] for v in row['step_ms_p50_p95']],color=color,label=k)
    bx.set(xlabel='Real frames',ylabel='Step p50 (ms)',title='Batch 1: dense masks and EF')
    bx.legend()
    fig.savefig(root/'jm_stream.png',dpi=180)


if __name__=='__main__':
    plot(Path(sys.argv[1]))
