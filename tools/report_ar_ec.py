"""Verify, plot and export only result tables. No model, raw video or TEST labels."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import tarfile
import tempfile


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def rows(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def seal(root):
    files = read(root/'DONE.json')
    for k,v in files.items():
        if sha(root/k)!=v:
            raise ValueError('Checksum mismatch: '+k)
    return files


def check(root,arms,smoke=False):
    history = {}
    for arm in arms:
        data = rows(root/arm/'metrics.csv')
        if not data:
            raise ValueError('No epochs')
        cols = ('epoch','visited_windows','observed_frames','window_sequence_sha256','successful_updates','lr')
        history[arm] = [tuple(r[c] for c in cols) for r in data]
    a,b = history.values()
    if a!=b:
        raise ValueError('Exposure or LR mismatch')
    frames = sum(int(v[2]) for v in a)
    updates = int(a[-1][4])
    if not smoke and (updates!=4680 or frames!=19077760):
        raise ValueError('Unexpected budget')
    return dict(epochs=len(a),frames=frames,updates=updates,same_exposure=True)


def early_epochs(folders):
    series = {arm:[float(r['M']) for r in rows(d/'ef.csv')] for arm,d in folders.items()}
    horizon = min(10,min(map(len,series.values())))
    return dict(common_epochs=horizon,descriptive_only=True,
                ef={arm:dict(min_M=min(v[:horizon]),last_M=v[horizon-1],
                             locked_epoch=read(folders[arm]/'lock.json')['ef']['epoch'])
                    for arm,v in series.items()})


def motion_plot(root,destination):
    import matplotlib.pyplot as plt
    history = rows(root/'EP/metrics.csv')
    stats = read(root/'mechanism.json')['diagnostic']
    fig,(a,b) = plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for key,label in [('motion','Prediction'),('zero_motion','Zero'),('fixed_motion','Calibration mean')]:
        a.plot([int(r['epoch']) for r in history],[float(r['train_'+key]) for r in history],label=label)
    a.set(xlabel='Epoch',ylabel='Normalized MSE',title='TRAIN: running prediction loss')
    for offset,label,values in [(-.17,'Initial',stats['calibration']['initial_by_transition']),
                                (.17,'Final',stats['final_by_transition'])]:
        b.bar([i+offset for i in (1,2,3)],[r['mse']/r['zero'] for r in values],.34,label=label)
    b.set(xticks=[1,2,3],xticklabels=['1 to 2','2 to 3','3 to 4'],ylabel='MSE / zero prediction MSE',
          title='Fixed TRAIN calibration batch')
    b.axhline(1,color='#606572',ls=':')
    for axis in (a,b):
        axis.legend(frameon=False)
        axis.spines[['right','top']].set_visible(False)
    fig.suptitle('EP   |   Motion diagnostics on training data only')
    fig.savefig(destination,dpi=160)
    plt.close(fig)


def plot(root,destination,arms,probes,reference=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors = ['#006e6b','#c25129']
    fig,axes = plt.subplots(2,2,figsize=(10,6.6),layout='constrained')
    ax,b,c,d = axes.flat
    for arm,col in zip(arms,colors):
        data = rows((reference if reference and arm=='E0' else root)/arm/'metrics.csv')
        for axis,name in [(ax,'train_pixel' if 'train_pixel' in data[0] else 'train_loss'),(b,'frames_per_second')]:
            axis.plot([int(x['epoch']) for x in data],[float(x[name]) for x in data],label=arm,color=col)
    ax.set(title='Masked reconstruction',ylabel='TRAIN loss')
    b.set(title='Training throughput',ylabel='Real frames / second')
    for arm in probes:
        col = '#535a6a' if arm=='AR400' else colors[arms.index(arm)]
        folder = (reference if reference and arm in ('AR400','E0') else root)/'probes'/arm
        for axis,name,key in [(c,'ef','M'),(d,'seg','D')]:
            curve = rows(folder/(name+'.csv'))
            line = [float(x[key]) for x in curve]
            epoch = read(folder/'lock.json')[name]['epoch']
            axis.plot(range(1,len(line)+1),line,label=arm,color=col)
            axis.scatter(epoch,line[epoch-1],color=col,edgecolor='white',s=52,zorder=4)
    c.set(title='VAL EF: 80, 96, 112, 128 frames',ylabel='Patient MAE (pp)')
    horizon = min(10,min(len(line.get_ydata()) for line in c.lines))
    c.axvspan(1,horizon,color='#708a95',alpha=.10,label=f'Common first {horizon}')
    d.set(title='VAL segmentation: both tracings',ylabel='Patient Dice (%)')
    for axis in axes.flat:
        axis.grid(axis='y',alpha=.25)
        axis.spines[['right','top']].set_visible(False)
        axis.legend(frameon=False)
        axis.set_xlabel('SSL epoch' if axis in (ax,b) else 'Frozen probe epoch')
    fig.suptitle('EchoNet-Dynamic   |   Equal SSL budgets and frozen transfer   |   Dots: selected epochs')
    fig.savefig(destination,dpi=160)
    plt.close(fig)


def export(root,dest,rolling,extension=None,reference=None):
    arms = ('RR','RS') if rolling else ('E0','EC')
    probes = arms if rolling else ('AR400',*arms)
    seal(root)
    files = ['comparison.csv','comparison.json']
    if extension:
        if rolling or reference is None or reference.resolve()==root.resolve():
            raise ValueError('Expected an independent E0 reference')
        arms,probes = (extension,),(extension,)
        seal(reference/'probes')
        audit = read(root/'mechanism.json')['exposure']
        if not audit['matched'] or audit['updates']!=4680 or audit['frames']!=19077760:
            raise ValueError('Missing matched exposure')
        if read(root/'probes'/extension/'protocol.json')['reference_seal']!=sha(reference/'probes/DONE.json'):
            raise ValueError('Reference changed')
        files.append('mechanism.json')
    else:
        audit = check(root,arms)
    audit['ssl'] = {}
    for arm in arms:
        d = root/arm
        seal(d)
        files.extend(arm+'/'+f for f in ['summary.json','metrics.csv','runtime.json','DONE.json'])
        request = read(d/'request.json')['config']
        audit['ssl'][arm] = dict(stage=request['stage'],training=request['training'],
                                 code=read(d/'protocol.json')['protocol']['code'])
    if rolling:
        files.append('physical_budget.json')
    locked = seal(root/'probes')
    expected = {'decision.json','TEST_LOCK.json','test_reference.json' if extension else 'test_pairs.json'}
    for arm in probes:
        expected.update(arm+'/'+k for k in ['val.json','val_ef.csv','val_seg.csv','ef.csv','seg.csv',
                                            'protocol.json','lock.json','test.json'])
    if set(locked)!=expected:
        raise ValueError('Unexpected files in probe result')
    files.extend('probes/'+f for f in sorted(expected))
    files.append('probes/DONE.json')
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        folders = {a:root/'probes'/a for a in probes}
        if extension:
            arms,probes = ('E0',extension),('AR400','E0',extension)
            folders.update({a:reference/'probes'/a for a in ('AR400','E0')})
        audit['early'] = early_epochs(folders)
        plot(root,tmp/'transfer.png',arms,probes,reference)
        (tmp/'budget.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
        hashes = {f:sha(root/f) for f in files}
        generated = ['transfer.png','budget.json']
        if extension=='EP':
            motion_plot(root,tmp/'motion.png')
            generated.append('motion.png')
        hashes.update({f:sha(tmp/f) for f in generated})
        (tmp/'SHA256.json').write_text(json.dumps(hashes,indent=2),encoding='utf-8')
        with tarfile.open(dest,'x:gz') as archive:
            for f in files:
                archive.add(root/f,arcname=f)
            for f in [*generated,'SHA256.json']:
                archive.add(tmp/f,arcname=f)
    print(sha(dest),dest)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('destination',type=Path)
    p.add_argument('--rolling',action='store_true')
    p.add_argument('--extension',choices=['EM','ES2','EP'])
    p.add_argument('--reference',type=Path)
    args = p.parse_args()
    export(args.root,args.destination,args.rolling,args.extension,args.reference)
