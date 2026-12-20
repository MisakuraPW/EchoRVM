"""Export sealed JR alignment results, never weights, image previews or raw identifiers."""
import argparse
import json
from pathlib import Path
import sys
import tarfile
import tempfile

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools.report_ar_ec import read,rows,seal,sha


def plot(root,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    data = rows(root/'JAlign/metrics.csv')
    epoch = [int(r['epoch']) for r in data]
    selected = read(root/'deployment/protocol.json')['epoch']
    if selected!=min(epoch,key=lambda e:float(data[e-1]['val_loss'])):
        raise ValueError('Unexpected selected epoch')
    fig,axes = plt.subplots(2,3,figsize=(12,6),layout='constrained')
    for axis,key,title in zip(axes.flat,
        ['train_ef','train_seg','train_edge','val_instant','val_dice_mean','val_loss'],
        ['EF (pp)','Raw segmentation loss','Edge correction loss','VAL M128 (pp)','VAL patient Dice (%)','VAL joint score']):
        line = [float(r[key])*(100 if key=='val_dice_mean' else 1) for r in data]
        axis.plot(epoch,line,'o-',color='#006b70')
        axis.axvline(selected,ls=':',color='#bb5020')
        axis.grid(axis='y',alpha=.25)
        axis.set(title=title,xticks=epoch,xlabel='Epoch')
        axis.spines[['right','top']].set_visible(False)
    name = read(root/'deployment/protocol.json').get('variant','JAlign')
    fig.suptitle(name+'  |  joint training and one shared selection')
    fig.savefig(output,dpi=160)
    plt.close(fig)


def export(root,destination):
    seal(root)
    seal(root/'JAlign')
    files = ['JAlign/'+name for name in ['summary.json','runtime.json','metrics.csv','DONE.json']]
    sealed = seal(root/'deployment')
    if set(sealed)!={'protocol.json','mirror.json','timing.json','decision.json','val.json','test.json',
                     'TEST_LOCK.json','val_ef.csv','val_seg.csv'}:
        raise ValueError('Incomplete or unrecognized deployment result')
    files += ['deployment/'+name for name in [*sealed,'DONE.json']]
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        plot(root,tmp/'alignment.png')
        hashes = {k:sha(root/k) for k in files}
        hashes['alignment.png'] = sha(tmp/'alignment.png')
        (tmp/'SHA256.json').write_text(json.dumps(hashes,indent=2),encoding='utf-8')
        with tarfile.open(destination,'x:gz') as tar:
            for f in files:
                tar.add(root/f,arcname=f)
            for f in ('alignment.png','SHA256.json'):
                tar.add(tmp/f,arcname=f)
    print(sha(destination),destination)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('dest',type=Path)
    args = p.parse_args()
    export(args.root,args.dest)
