"""Visual comparison of instantaneous vs case-averaged EF on development patients."""
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def plot(root):
    val = json.loads((root/'val.json').read_text())
    full = val['full_video']['all']
    fig,(ax,bx) = plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for k,color in [('JM','#137C85'),('JR','#B95328')]:
        group = val['prefix_cohorts']['192']['all']
        t = list(range(64,193,16))
        ax.plot(t,[group[f'mae{i}'][k] for i in t],'.-',color=color,label=k)
        bx.plot(['First','Last','All mean','Instant'],
                [full[k][m]['mae'] for m in ('first','last_real','mean_all','instant')],
                'o',markersize=7,color=color,label=k)
    ax.set(xlabel='Frames arrived',ylabel='EF MAE (pp)',title=f"VAL: matched to 192, n={group['n']}")
    bx.set(ylabel='Patient-weighted MAE (pp)',title=f"VAL: complete videos, n={full['n']}")
    for a in (ax,bx):
        a.legend()
    fig.savefig(root/'jr_stream.png',dpi=180)


if __name__=='__main__':
    plot(Path(sys.argv[1]))
