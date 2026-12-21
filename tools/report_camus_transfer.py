"""Choose a complete CAMUS arm using VAL only, then summarize sealed aggregates."""
import argparse
import csv
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from research_pipeline.artifacts import digest, file_hash as sha


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def checked(folder, file):
    done = read(folder/'DONE.json')
    if file not in done or sha(folder/file) != done[file]:
        raise ValueError(f'Missing or changed {file} in {folder}')
    return read(folder/file)


def row(name, split, scores):
    ef = scores['ef_pp']
    primary = scores.get('primary','mean_views')
    main = ef[primary]
    seg = scores['native']['all']
    if main['n'] != 50 or seg['frames'] != 200 or scores['patients'] != 50:
        raise ValueError('Incomplete official split')
    return dict(method=name, split=split, readout=primary, patients=main['n'],
                EF_MAE=main['mae'], EF_RMSE=main['rmse'], EF_bias=main['bias'],
                EF_r=main['pearson'], EF_R2=main['r2'],
                A2C_MAE=ef['2CH']['mae'], A4C_MAE=ef['4CH']['mae'],
                A2C_direct_MAE=ef.get('2CH_direct',ef['2CH'])['mae'],
                A4C_direct_MAE=ef.get('4CH_direct',ef['4CH'])['mae'],
                A4C_shape_MAE=ef.get('4CH_shape',{}).get('mae'),
                A4C_GM_MAE=ef.get('4CH_good_medium',{}).get('mae'),
                A4C_GM_n=ef.get('4CH_good_medium',{}).get('n'),
                A4C_poor_MAE=ef.get('4CH_poor',{}).get('mae'),
                A4C_poor_n=ef.get('4CH_poor',{}).get('n'),
                mean_views_MAE=ef['mean_views']['mae'], shape_MAE=ef.get('shape',{}).get('mae'),
                GM_MAE=ef['both_good_or_medium']['mae'], GM_n=ef['both_good_or_medium']['n'],
                poor_MAE=ef['any_poor']['mae'], poor_n=ef['any_poor']['n'],
                frames=seg['frames'], mDice=seg['macro']['dice_pct'], mIoU=seg['macro']['iou_pct'],
                LV=seg['LV']['dice_pct'], MYO=seg['MYO']['dice_pct'], LA=seg['LA']['dice_pct'],
                ED=scores['native']['ED']['macro']['dice_pct'], ES=scores['native']['ES']['macro']['dice_pct'],
                HD95_mm=seg['macro']['hd95_mm'], ASSD_mm=seg['macro']['assd_mm'])


def decision(ref, candidate, *, balanced=False):
    ef = ref['EF_MAE'] - candidate['EF_MAE']
    dice = candidate['mDice'] - ref['mDice']
    def reaches(gain, boundary):
        return gain >= boundary or math.isclose(gain, boundary, abs_tol=1e-10)
    if balanced:
        myo = candidate['MYO'] - ref['MYO']
        four = ref['A4C_MAE'] - candidate['A4C_MAE']
        score = ef + .5*dice + .15*four
        safe = reaches(ef,-.1) and reaches(dice,-.1) and reaches(myo,-.15)
        signal = reaches(ef,.15) or reaches(dice,.2) or reaches(four,.4)
        return dict(ef_gain=ef, dice_gain=dice, myo_gain=myo, four_gain=four,
                    eligible=safe and signal and score>0, score_gain=score)
    passed = ((reaches(ef, .2) and reaches(dice, -.1)) or
              (reaches(dice, .3) and reaches(ef, -.1)))
    return dict(ef_gain=ef, dice_gain=dice, eligible=passed, score_gain=ef+.5*dice)


def select(runs, *, balanced=False):
    results, hashes = {}, set()
    for name, folder in runs.items():
        protocol = checked(folder,'protocol.json')
        val = checked(folder,'validation.json')
        lock = checked(folder,'VAL_LOCK.json')
        if (protocol['smoke'] or lock['smoke'] or lock['split']!='validation' or
                lock['protocol'] != digest(protocol) or
                (protocol['train_views'], protocol['val_views']) != (800, 100) or
                not math.isclose(lock['score'],val['score'],abs_tol=.0001)):
            raise ValueError(f'{name} is not a complete VAL-selected model')
        hashes.add((protocol['source_sha256'],protocol['split'],protocol['dev'],protocol['seed']))
        if sha(folder/'history.csv') != lock['history_hash']:
            raise ValueError('Training history hash mismatch')
        with (folder/'history.csv').open(encoding='utf-8-sig',newline='') as src:
            history = list(csv.DictReader(src))
        if len(history) != lock['epochs_trained'] or not history:
            raise ValueError('Incomplete training history')
        best = min(history,key=lambda r:float(r['score']))
        if int(best['epoch']) != lock['epoch'] or not math.isclose(float(best['score']),lock['score']):
            raise ValueError('Unexpected selected epoch')
        valrow = row(name,'VAL',val)
        if not results:
            ref = valrow
        if name in results or not name:
            raise ValueError('Use distinct non-empty arm names')
        results[name] = dict(model=lock['sha256'], protocol=lock['protocol'],
                             epoch=lock['epoch'], trained=len(history),
                             mean_s=math.fsum(float(r['seconds']) for r in history)/len(history),
                             val_hash=sha(folder/'validation.json'), val=valrow,
                             **decision(ref,valrow,balanced=balanced))
    if len(hashes)!=1:
        raise ValueError('Source weights, split, seed or development inputs differ')
    baseline = next(iter(results))
    winner = max([baseline]+[k for k,v in results.items() if v['eligible']],
                 key=lambda k:results[k]['score_gain'])
    if balanced:
        return dict(baseline=baseline, selected=winner, arms=results, balanced=True,
                    rule='VAL vs first arm: paired EF and mDice gains >=-0.10 pp, MYO >=-0.15. '
                         'Require paired EF >=0.15, mDice >=0.20 or 4CH MAE gain >=0.40. '
                         'Maximize positive EF gain + 0.50*mDice gain + 0.15*4CH gain. Earlier wins ties.')
    return dict(baseline=baseline, selected=winner, arms=results,
                rule='VAL only: EF gain >=0.20 or native macro Dice gain >=0.30 pp; other gain >=-0.10. '
                     'Rank survivors by EF gain + 0.5*Dice gain; earlier arm breaks ties.')


def table(path, rows):
    with path.open('w',encoding='utf-8-sig',newline='') as dest:
        writer = csv.DictWriter(dest,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def structures(name, split, scores):
    for group in ('all', 'ED', 'ES', '2CH', '4CH'):
        report = scores['native'][group]
        if report['frames'] != (200 if group == 'all' else 100):
            raise ValueError('Incomplete native structure panel')
        for label in ('LV', 'MYO', 'LA', 'macro'):
            v = report[label]
            yield dict(method=name, split=split, subset=group, structure=label,
                       frames=report['frames'], Dice_pct=v['dice_pct'], IoU_pct=v['iou_pct'],
                       global_Dice_pct=v.get('global_dice_pct'), HD95_mm=v.get('hd95_mm'),
                       ASSD_mm=v.get('assd_mm'), undefined_surface_count=v.get('empty_surface'))


def differences(name, groups):
    def record(view, subset, metric, v):
        lo, hi = v.get('ci95', (None, None))
        return dict(method=name, view=view, subset=subset, metric=metric, patients=v['n'],
                    baseline=v.get('baseline'), candidate=v.get('candidate'),
                    candidate_minus_baseline=v.get('delta'), CI95_low=lo, CI95_high=hi)
    for group in ('all', 'any_at_most_16', 'both_over_16', 'any_tail_1_to_4', 'no_tail_1_to_4'):
        if group not in groups:
            continue
        for key in ('mae', 'dice_pct', 'same_formula_without_joint_training', 'LV', 'MYO', 'LA'):
            if key in groups[group]:
                yield record('paired views', group, key, groups[group][key])
    for view in ('2CH', '4CH'):
        for subset, stats in groups[view].items():
            for key in ('single_view_mae', 'dice_pct', 'vs_same_weights_direct'):
                if key not in stats:
                    continue
                yield record(view, subset, key, stats[key])


def plot_intervals(path, lock, paired):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    names = [k for k in lock['arms'] if k != lock['baseline']]
    panels = [('mae','Reduction in EF MAE (pp)',-1), ('dice_pct','Increase in native mDice (pp)',1)]
    if lock.get('balanced'):
        panels = [('mae','Paired EF MAE',-1), ('4CH','4CH EF MAE',-1),
                  ('dice_pct','Macro Dice',1), ('MYO','Myocardium Dice',1)]
    fig, axes = plt.subplots(1,len(panels),figsize=(14.8 if len(panels)>2 else 11.4,3.15+.52*len(names)))
    fig.subplots_adjust(left=.17,right=.968,bottom=.26,top=.75,wspace=.31)
    fig.text(.04,.917,'CAMUS   |   Paired validation changes',size=16,weight='bold',color='#172b37')
    fig.text(.04,.851,'50 patients. Gains in percentage points: lower MAE or higher Dice is shown to the right.',size=11)
    for j, (ax, (key, title, sign)) in enumerate(zip(axes, panels)):
        ax.axvline(0,color='#5b6771',ls='--',lw=1)
        ax.set_title(title,loc='left',fontsize=11,pad=9)
        limit = .05
        for i,name in enumerate(names):
            group = paired[lock['arms'][name]['model']]
            v = group['4CH']['all']['single_view_mae'] if key=='4CH' else group['all'][key]
            lo,hi = sorted(sign*t for t in v['ci95'])
            d = sign*v['delta']
            limit = max(limit,abs(lo),abs(hi))
            selected = name == lock['selected']
            color = '#00775e' if selected else '#3e608d'
            ax.plot([lo,hi],[i,i],lw=1.9,color=color,marker='|',ms=8)
            ax.scatter(d,i,s=49,marker='D' if selected else 'o',color=color,zorder=3)
        ax.set_yticks(range(len(names)),names if j==0 else ['']*len(names))
        ax.set_xlim(-1.1*limit,1.1*limit)
        ax.set_ylim(len(names)-.4,-.6)
        ax.grid(axis='x',color='#d8dde1',lw=.6,alpha=.6)
        ax.set_axisbelow(True)
        ax.spines[['left','right','top']].set_visible(False)
        ax.tick_params(axis='y',length=0,pad=12)
    fig.text(.04,.118,f"Reference: {lock['baseline']}     |     VAL selection: {lock['selected']}",size=10.5,weight='bold')
    fig.text(.04,.055,'95% percentile intervals from 5,000 paired patient resamples. Descriptive after selection; single training seed.',size=9.5)
    fig.savefig(path/'val_changes.png',dpi=175)
    fig.savefig(path/'val_changes.pdf')
    plt.close(fig)


def plot_training(out, runs, lock):
    """Display a common post-warmup scale per metric, keeping every epoch in the table."""
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    histories = {}
    for name, folder in runs.items():
        with (folder/'history.csv').open(encoding='utf-8-sig', newline='') as src:
            history = list(csv.DictReader(src))
        epochs = [int(r['epoch']) for r in history]
        if epochs != list(range(1, lock['arms'][name]['trained']+1)):
            raise ValueError('Non-contiguous CAMUS training trace')
        histories[name] = [dict(method=name, locked=e == lock['arms'][name]['epoch'], **r)
                           for e,r in zip(epochs,history)]
    table(out/'all_epochs.csv', [r for history in histories.values() for r in history])
    series = [('loss','Training loss'), ('mae','VAL EF MAE (pp)'),
              ('macro','VAL mDice at 112 (%)'), ('score','VAL selection score')]
    n = len(runs)
    with plt.rc_context({'pdf.fonttype':42,'font.size':9,'axes.spines.top':False,
                         'axes.spines.right':False,'axes.spines.left':False}):
        fig, axes = plt.subplots(n,4,squeeze=False,sharex=True,sharey='col',figsize=(14,3.4+n*1.1))
        fig.subplots_adjust(left=.198,right=.974,bottom=.105,top=.849,hspace=.43,wspace=.29)
        fig.text(.035,.95,'CAMUS   |   Training and joint validation',size=18,weight='bold',color='#172b37')
        fig.text(.035,.912,'Epochs 4-50 after warm-up. The orange diamond marks the same locked checkpoint across all four metrics.',
                 size=11,color='#344b5b')
        for i,(name,history) in enumerate(histories.items()):
            series_rows = history[3:]
            xs = [int(r['epoch']) for r in series_rows]
            middle = sum(axes[i,0].get_position().intervaly)/2
            chosen = name == lock['selected']
            fig.text(.035,middle+.008,name,weight='bold',size=10.5,color='#172b37',va='center')
            badge = 'Selected   |   ' if chosen else ''
            fig.text(.035,middle-.013,badge+f"Epoch {lock['arms'][name]['epoch']} of {len(history)}",
                     size=9,color='#354e60',va='center')
            for j,(key,title) in enumerate(series):
                ax = axes[i,j]
                ys = [float(r[key]) for r in series_rows]
                if i == 0:
                    ax.set_title(title,loc='left',weight='bold',color='#182c38',pad=12)
                ax.set_axisbelow(True)
                ax.grid(axis='y',color='#d8e0e4',linewidth=.65)
                ax.spines['bottom'].set_color('#b3bdc5')
                ax.tick_params(length=0, pad=4,colors='#364c59',labelleft=True)
                ax.locator_params(axis='y',nbins=3)
                ax.plot(xs,ys,color='#12665e' if chosen else '#275883',lw=1.5)
                for x,y,r in zip(xs,ys,series_rows):
                    if r['locked']:
                        ax.scatter(x,y,s=37,marker='D',c='#ae470c',edgecolors='white',linewidth=.7,zorder=4)
                ax.set_xticks([4,10,20,30,40,50])
                ax.set_xlim(3,51)
                if i==n-1:
                    ax.set_xlabel('Epoch',color='#364c59')
        fig.text(.035,.027,'Raw epochs, no smoothing. Lines end at the last completed epoch. Full traces including warm-up: all_epochs.csv.',
                 size=10,color='#344b5b')
        fig.savefig(out/'training_overview.png',dpi=165)
        fig.savefig(out/'training_overview.pdf')
        plt.close(fig)


def report(out, runs, lock, files):
    paired = {}
    relative = []
    by_hash = {arm['model']:name for name,arm in lock['arms'].items()}
    for path in files:
        pack = read(path)
        if pack['split'] != 'validation' or pack['sha256'] != lock['arms'][lock['baseline']]['model']:
            raise ValueError('Incompatible paired replay')
        for arm in pack['arms'].values():
            paired[arm['sha256']] = arm['paired']
        for item in pack.get('contrasts', []) + ([pack['additional']] if 'additional' in pack else []):
            ref, target = [by_hash[pack['arms'][item[k]]['sha256']] for k in ('baseline','candidate')]
            relative.extend(differences(f'{target} vs {ref}', item['paired']))
    rows, details, changes = [], [], []
    for name, folder in runs.items():
        selected = lock['arms'][name]
        if files and name != lock['baseline']:
            data = paired[selected['model']]
            group = data['all']
            for key,field in [('mae','EF_MAE'),('dice_pct','mDice')]:
                baseline = lock['arms'][lock['baseline']]['val'][field]
                if (group[key]['n'] != 50 or
                        not math.isclose(group[key]['baseline'], baseline, abs_tol=1.e-4) or
                        not math.isclose(group[key]['candidate'],selected['val'][field],abs_tol=1.e-4)):
                    raise ValueError('Unexpected replay mismatch')
            changes.extend(differences(name, data))
        raw = checked(folder,'testing.json')
        test = row(name,'TEST',raw)
        details.extend(structures(name, 'VAL', checked(folder,'validation.json')))
        details.extend(structures(name, 'TEST', raw))
        for values in (selected['val'], test):
            rows.append(dict(**values, selected=name==lock['selected'], epoch=selected['epoch'],
                             epochs_trained=selected['trained'], mean_epoch_s=selected['mean_s']))
    table(out/'metrics.csv',rows)
    table(out/'structures.csv',details)
    if lock.get('balanced'):
        plot_training(out,runs,lock)
    if paired:
        table(out/'val_paired.csv',changes+relative)
        plot_intervals(out,lock,paired)


def read_quality(folder, selection, lock):
    meta = checked(folder,'protocol.json')
    if meta['selection'] != sha(selection) or meta['selected'] != lock['selected']:
        raise ValueError('Quality run did not use the locked selection')
    path = folder/'quality.csv'
    if sha(path) != read(folder/'DONE.json')['quality.csv']:
        raise ValueError('Changed quality table')
    with path.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    expected = {(name,split,scope,grade) for name in lock['arms']
                for split in ('VAL','TEST')
                for scope in ('2CH','4CH','paired_worst','views_pooled')
                for grade in ('Good','Medium','Poor','All','Good+Medium')}
    keys = {(r['method'],r['split'],r['scope'],r['quality']) for r in rows}
    if keys != expected or len(rows) != len(keys):
        raise ValueError('Quality table coverage mismatch')
    return rows


def plot_quality(out, lock, rows):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib.patches import Rectangle
    base, selected = lock['baseline'], lock['selected']
    # A retained baseline should not generate an empty comparison with itself.
    if base == selected and lock.get('balanced'):
        others = [k for k in lock['arms'] if k != base]
        if others:
            selected = max(others, key=lambda k:lock['arms'][k]['score_gain'])
    retained = selected != lock['selected']
    data = {(r['method'],r['scope'],r['quality']):r for r in rows if r['split']=='TEST'}
    fig, ax = plt.subplots(figsize=(11.5,7.1))
    fig.subplots_adjust(left=.035, bottom=.02, top=.99, right=.98)
    ax.set(xlim=(0,100),ylim=(0,100))
    ax.axis('off')
    def label(x,y,s,size=10,weight='normal',color='#22384a',align='left'):
        ax.text(x,y,s,va='center',ha=align,fontsize=size,fontweight=weight,color=color)
    label(0,95,'CAMUS   |   Test results by image quality',17,'bold')
    if retained:
        label(0,89,f'Retained baseline: {base}      /      Challenger by VAL score (not promoted): {selected}',10.5)
    else:
        label(0,89,f'Baseline: {base}      /      Selected on validation: {selected}      /      Same patients and acquisitions',10.5)
    label(47,82,'EF MAE (pp), lower is better',11,'bold',align='center')
    label(83,82,'mDice (%), higher is better',11,'bold',align='center')
    other = 'Challenger' if retained else 'Selected'
    for x,title in zip([0,14,26,40,52,63,75,87,99],
                       ['Input','Quality','n','Baseline',other,'Change','Baseline',other,'Change']):
        label(x,77,title,10,'bold',align='left' if x<26 else 'right')
    for j,(scope,title) in enumerate([('paired_worst','Both views'),('4CH','4CH'),('2CH','2CH')]):
        y = 71 - j*21
        ax.hlines(y+3,0,100,color='#b8c8ce',linewidth=.7)
        for i,grade in enumerate(['All','Good','Medium','Poor']):
            a,b = (data[name,scope,grade] for name in (base,selected))
            if a['patients'] != b['patients']:
                raise ValueError('Unmatched quality panels')
            pos=y-4.7*i
            if i==0:
                ax.add_patch(Rectangle((0,pos-2.35),100,4.75,fc='#eef3f5',ec='none'))
                label(.6,pos,title,10,'bold')
            label(14,pos,grade)
            label(26,pos,a['patients'],align='right')
            for field,x,sign in [('EF_MAE',40,-1),('mDice',75,1)]:
                if not b[field]:
                    label(x+12,pos,'n/a',align='right')
                    continue
                first,last = float(a[field]),float(b[field])
                gain = (last-first)*sign
                color = '#147360' if gain>=.005 else ('#a44415' if gain<=-.005 else '#596671')
                label(x,pos,f'{first:.2f}',align='right')
                label(x+12,pos,f'{last:.2f}',weight='bold',align='right')
                label(x+23.5,pos,f'{last-first:+.2f}',color=color,align='right')
    label(0,8,f'Change = {other.lower()} minus baseline in percentage points. Green indicates improvement; orange indicates deterioration.',9.6)
    label(0,3.8,'Paired quality takes the worse view. Single views use their own grade. Small groups are descriptive, not model-selection criteria.',9.3)
    fig.savefig(out/'quality_test.png',dpi=170)
    fig.savefig(out/'quality_test.pdf')
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', nargs=2, action='append', required=True, metavar=('LABEL','SEALED_DIRECTORY'))
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--balanced',action='store_true',
                   help='Follow-up selection including 4CH EF improvement and a myocardial Dice guard')
    p.add_argument('--report',action='store_true',help='Read only sealed aggregate TEST metrics after VAL selection')
    p.add_argument('--paired', type=Path, nargs='*', default=[])
    p.add_argument('--quality-dir',type=Path,help='Verified supplemental quality aggregates (report only)')
    args = p.parse_args()
    runs = {name:Path(path) for name,path in args.run}
    if len(runs) != len(args.run):
        p.error('Duplicate labels')
    args.out.mkdir(parents=True,exist_ok=True)
    lock = select(runs, balanced=args.balanced)
    dest = args.out/'selection.json'
    if args.report:
        if not dest.is_file() or read(dest)!=lock:
            raise RuntimeError('Missing or changed VAL selection')
        report(args.out,runs,lock,args.paired)
        if args.quality_dir:
            rows = read_quality(args.quality_dir,dest,lock)
            table(args.out/'quality_selected.csv',[r for r in rows if r['method'] in
                                                  {lock['baseline'], lock['selected']}])
            plot_quality(args.out,lock,rows)
    else:
        with dest.open('x',encoding='utf-8') as f:
            json.dump(lock,f,indent=2,allow_nan=False)
    print('Selected using VAL:',lock['selected'])


if __name__ == '__main__':
    main()
