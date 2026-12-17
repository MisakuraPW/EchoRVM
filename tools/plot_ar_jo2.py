"""Plot sealed JO2 versus JO natural readout and sensitivity results."""
import json
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def draw(root):
    plots = root/'plots'
    plots.mkdir(exist_ok=True)
    fig, axes = plt.subplots(2,3,figsize=(11,6),layout='constrained')
    for i,split in enumerate(['val','test']):
        data = json.loads((root/(split+'.json')).read_text())
        chart = data['sensitivity']
        for model,color in [('JO','#575d77'),('JO2','#117b79')]:
            for k,origin in enumerate([0,7]):
                x = range(64,129,16)
                axes[i,k].plot(x,[chart['ef']['metrics'][f'mae{origin}_{t}'][model] for t in x],
                               'o-',ms=3,color=color,label=model)
                axes[i,k].set(xticks=list(x),xlabel='Arrived frames',ylabel='MAE (pp)',
                              title=f"{split.upper()} origin {origin}, n={chart['ef_n']}")
        axes[i,0].legend(frameon=False)
        ax = axes[i,2]
        ax.axvline(0,color='black',lw=.8)
        labels = []
        for j,k in enumerate(('all','early','later','ED','ES')):
            r = data['seg_vs_JO'][k]
            ax.hlines(j,*r['ci_pp'],color='#117b79')
            ax.scatter(r['delta_pp'],j,color='#117b79')
            labels.append(k)
        ax.set_yticks(range(len(labels)),labels)
        ax.invert_yaxis()
        ax.set(title='Natural patient Dice',xlabel='JO2 minus JO (pp), paired 95% CI')
    fig.savefig(plots/'joint_pair.png',dpi=170)
    plt.close(fig)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    draw(p.parse_args().root)
