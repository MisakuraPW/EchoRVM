"""EFOV: 40 TRAIN-only continuation epochs and one matched pair of frozen task probes."""
import argparse
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch

from research_pipeline import ar_ec, ar_efov
from research_pipeline.artifacts import file_hash, mark_done, run_lock, verify_done, write_json
from research_pipeline.config import safe_name, validate
from tools import report_ar_ec as report, run_ar_extension as extension
from tools import run_ar_ec as ec, run_ar_ec_probes as probes
from tools.run_ar_t1 import archive
from tools.run_patch8_stage_a import lock_selection, read

ROOT = ec.FS/'outputs_ar_t7'
ARM = 'EFOV'
COMMON = ['protocol.json','template.json','mechanism.json','decision.json','val.json','lock.json',
          'probe.json','metrics.csv','ef.csv','seg.csv','val_ef.csv','val_seg.csv','summary.json','runtime.json']
FORMAL = COMMON+['TEST_LOCK.json','test.json','test_reference.json','training.png','visibility.png']


def plan(tag, smoke):
    cfg = ec.plan(tag,smoke)
    records = read(Path(cfg['data']['ssl_manifest']))['videos']
    template, diag = ar_efov.template(records)
    if (template['train']!=7465 or len(template['blank'])!=40 or diag['segments']['n']!=768
            or template['fit_sha']==diag['audit_sha']):
        raise ValueError('Unexpected TRAIN inventory or template')
    cfg['stages'] = [dict(id=ARM,kind='mae',source=str(ec.SOURCE),template_fov=template)]
    if not smoke:
        cfg['runtime'].update(batch_candidates=[16,32],checkpoint_candidates=[False],
                              thread_candidates=[2,4],probe_updates=4,probe_warmup_updates=1)
    return validate(cfg), diag


def visibility(path, template, diag):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    blocked = np.zeros(196,bool)
    blocked[template['blank']] = True
    old, new = np.full(196,19/196), (~blocked)*19/(~blocked).sum()
    fig, axes = plt.subplots(1,3,figsize=(11,3.8),layout='constrained')
    for ax,x,key,top in zip(axes,[np.array(diag['occupied'])/512,old,new],
                         ['TRAIN scan occupancy (512)','E0 visibility','EFOV visibility'],[1,.13,.13]):
        im = ax.imshow(100*x.reshape(14,14),vmin=0,vmax=100*top,cmap='viridis',interpolation='nearest')
        ax.set(title=key,xticks=[],yticks=[])
        fig.colorbar(im, ax=ax, fraction=.047, label='%')
    z = diag['segments']
    fig.suptitle(f"19 visible sites per tube: expected all-black sites {z['E0']:.3f} to {z['EFOV']:.3f}"
                 " (192 other TRAIN videos)")
    fig.savefig(path,dpi=160)
    plt.close(fig)


def align(current, prior):
    scores = {}
    for task in ('ef','seg'):
        def labels(folder):
            rows = report.rows(folder/('val_'+task+'.csv'))
            if task=='ef':
                pairs = {r['case']:(int(r['n']),float(r['target'])) for r in rows}
            else:
                pairs = {(r['case'],int(r['f'])):int(r['t']) for r in rows}
            if len(pairs)!=len(rows):
                raise ValueError('Duplicate probe row')
            return pairs
        here = labels(current)
        if any(labels(prior/k)!=here for k in ('E0','AR400')):
            raise ValueError('Changed probe targets or frame coverage')
        scores[task] = len(here)
    return scores


def run(tag,cfg,diag,dest):
    smoke = cfg['smoke']
    stage = cfg['stages'][0]
    name = cfg['run']['tag']
    root = ec.ROOT/'result'/name
    ref = ec.ROOT/'result'/('ar_ec_20261220'+('_smoke' if smoke else ''))
    control = read(ref/'E0/request.json')['config']
    if (not verify_done(ref/'E0') or not verify_done(ref/'probes')
            or any(control[k]!=cfg[k] for k in ('training','data','model'))):
        raise ValueError('Missing E0 or mismatched training conditions')
    template = stage['template_fov']
    lock_selection(dest/'template.json',dict(template=template,diagnostic=diag))
    lock_selection(dest/'protocol.json',dict(smoke=smoke,tag=name,source=ar_ec.SOURCE,
        template_sha=template['sha256'],control=file_hash(ref/'probes/DONE.json'),
        code=[file_hash(f) for f in (__file__,ar_ec.__file__,ar_efov.__file__,probes.__file__)],
        mask='Stable partition of original tube permutation. All sites retained in decoder. '
             'Reconstruction losses across mask distributions are not directly comparable.',
        selection='Last SSL epoch; earliest VAL min M and max patient Dice. Must pass E0 and AR400 separately. '
                  'A-R400 parent all-split unlabeled, new continuation TRAIN-only.'))
    if smoke:
        extension.smoke_audit(cfg)
    if shutil.disk_usage(ROOT).free<12*2**30:
        raise OSError('Insufficient free space')
    ec.execute(cfg)
    ec.verify(cfg)
    exposure = extension.check_exposure(root/ARM,ref/'E0',smoke)
    path = extension.source(name,ARM)
    payload = torch.load(path,map_location='cpu',weights_only=False)
    if (payload['config']['pretraining_data_protocol']['template_fov']!=template or
            any('efov' in k for k in payload['model'])):
        raise ValueError('Wrong provenance or persistent template in model')
    del payload
    probes.run(tag,smoke,rolling_sources={ARM:path},reference=ref/'probes')
    folder = root/'probes'
    if not verify_done(folder):
        raise ValueError('Missing transfer seal')
    candidate = folder/ARM
    aligned = align(candidate,ref/'probes')
    info = read(candidate/'protocol.json')
    if (info['source']!=file_hash(path) or info['reference_seal']!=file_hash(ref/'probes/DONE.json')
            or (not smoke and aligned!=dict(ef=1279,seg=2576))):
        raise ValueError('Probe signature mismatch')
    folders = dict(E0=ref/'probes/E0', AR400=ref/'probes/AR400', EFOV=candidate)
    write_json(dest/'mechanism.json',dict(exposure=exposure,early=report.early_epochs(folders),matched=aligned,
                                         source=file_hash(path),seal=file_hash(folder/'DONE.json')))
    decision = read(folder/'decision.json')
    write_json(dest/'decision.json',dict(decision,split='val',
               candidate=bool(decision['meets_E0'] and decision['meets_AR400'])))
    for file in ['metrics.csv','summary.json','runtime.json']:
        shutil.copyfile(root/ARM/file,dest/file)
    for file in ['ef.csv','seg.csv','lock.json','val_ef.csv','val_seg.csv','val.json']:
        shutil.copyfile(candidate/file,dest/file)
    shutil.copyfile(candidate/'protocol.json',dest/'probe.json')
    if not smoke:
        for file in ['TEST_LOCK.json','test_reference.json']:
            shutil.copyfile(folder/file,dest/file)
        shutil.copyfile(candidate/'test.json',dest/'test.json')
        if read(dest/'TEST_LOCK.json')['weights'][ARM]!=read(dest/'lock.json'):
            raise ValueError('Incorrect probe lock')
        report.plot(root,dest/'training.png',('E0',ARM),('AR400','E0',ARM),ref)
        visibility(dest/'visibility.png',template,diag)
    mark_done(dest,COMMON if smoke else FORMAL)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['plan','smoke','run'])
    parser.add_argument('--tag',required=True,type=safe_name)
    args = parser.parse_args()
    smoke = args.action=='smoke'
    cfg,diag = plan(args.tag,smoke)
    print('TRAIN diagnostic:',diag['segments']['n'],diag['segments']['E0'],diag['segments']['EFOV'],flush=True)
    if args.action=='plan':
        return
    dest = ROOT/'result'/cfg['run']['tag']
    with run_lock(dest):
        if not verify_done(dest):
            run(args.tag,cfg,diag,dest)
        elif read(dest/'protocol.json')['smoke']!=smoke:
            raise ValueError('Smoke/formal collision')
        if not smoke:
            archive(dest,FORMAL)


if __name__=='__main__':
    main()
