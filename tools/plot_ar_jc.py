"""Plot actual dense timing and patient-specific cache; never infer total VRAM from the latter."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    p = argparse.ArgumentParser()
    p.add_argument('directory',type=Path)
    d = p.parse_args().directory
    timing = json.loads((d/'timing.json').read_text())
    fig,axes = plt.subplots(2,2,figsize=(12,7),layout='constrained')
    for col,n in enumerate([128,256]):
        t = list(range(16,n+1,16))
        for k,c in zip(['raw','projected','folded'],['#4f5663','#007b73','#ad3943']):
            stats = timing[str(n)][k]
            med,upper = zip(*stats['step_ms_p50_p95'])
            axes[0,col].plot(t,med,'.-',label=k,color=c)
            axes[0,col].plot(t,upper,':',color=c)
            axes[1,col].plot(t,[b/1024 for b in stats['live_bytes']],'.-',label=k,color=c)
        axes[0,col].set(title=f'{n} frames | p50 solid, p95 dotted',ylabel='Step time (ms)')
        axes[1,col].set(ylabel='State + FIFO / summaries (KiB)',xlabel='Frames seen',yscale='log')
        for ax in axes[:,col]:
            ax.set_xticks(t)
            ax.grid(alpha=.18)
            ax.legend(frameon=False)
    fig.suptitle('One locked JE | EF and dense masks | patient state excludes weights and workspace')
    fig.savefig(d/'deployment.png',dpi=175)


if __name__=='__main__':
    main()
