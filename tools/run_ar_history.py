"""TRAIN-only history SSL study. Last SSL epoch, paired VAL locks, then held-out transfer."""
import argparse
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch

from research_pipeline import ar_ec, ar_visibility, mae_execution
from research_pipeline.artifacts import file_hash, mark_done, run_lock, verify_done, write_json
from research_pipeline.config import safe_name, stage_config, validate
from tools import audit_ar_visibility, report_ar_ec as report
from tools import run_ar_ec as ec, run_ar_ec_probes as probes
from tools.run_ar_bridge import TRANSFER
from tools.run_ar_extension import check_exposure, source
from tools.run_ar_t1 import archive
from tools.run_ar_t7 import align
from tools.run_patch8_stage_a import lock_selection, read

ROOT = ec.FS / 'outputs_ar_history'
SSL = ['metrics.csv', 'summary.json', 'runtime.json']
COMMON = SSL + TRANSFER + ['protocol.json', 'mechanism.json', 'decision.json', 'probe.json']
FORMAL = COMMON + ['TEST_LOCK.json', 'test.json', 'test_reference.json', 'training.png']
VARIANTS = {'EVisible': False, 'EVisibleDual': True}
CONTROL = 'ar_ec_20261220'


def plan(tag, arm, smoke):
    cfg = ec.plan(tag, smoke)
    cfg['adapter'] = 'research_pipeline.ar_visibility:build'
    cfg['stages'] = [dict(id=arm, kind='mae', source=str(ec.SOURCE))]
    if not smoke:
        cfg['runtime'].update(batch_candidates=[16, 32], checkpoint_candidates=[False],
                              thread_candidates=[2, 4], probe_updates=4, probe_warmup_updates=1)
    return validate(cfg)


def history_panel(cfg, path, arm):
    exp = ar_ec.build(stage_config(cfg, cfg['stages'][0]), dict(cfg['stages'][0], id='E0'), ec.SOURCE, 'cpu')
    dataset = exp.train
    del exp
    panel = {}
    # Smoke runs subsample TRAIN, but the pretrained controls are durable, verified artifacts.
    for name, weight, direct in [('E0', source(CONTROL, 'E0'), True), ('EC', source(CONTROL, 'EC'), False),
                                 (arm, path, VARIANTS[arm])]:
        panel[name] = audit_ar_visibility.audit(weight, dataset, direct, cfg['smoke'])
    if len({z['panel'] for z in panel.values()}) != 1:
        raise ValueError('Unmatched history audit')
    return dict(train_audit=panel, interpretation='Matched pixel coordinates, not matched anatomical tissue. '
                'Positive means a reduction in reconstruction error, not necessarily better transfer. '
                'Far/near gains and interaction are [mean, bootstrap 2.5%, 97.5%] across TRAIN videos.')


def run(tag, arm, smoke, dest, common=COMMON, formal=FORMAL):
    cfg = plan(tag, arm, smoke)
    name = cfg['run']['tag']
    root = ec.ROOT / 'result' / name
    ref = ec.ROOT / 'result' / (CONTROL + ('_smoke' if smoke else ''))
    for base in ('E0', 'EC'):
        control = read(ref / base / 'request.json')['config']
        if not verify_done(ref / base) or any(control[k] != cfg[k] for k in ('training', 'data', 'model')):
            raise ValueError('Changed ' + base + ' recipe')
    if not verify_done(ref / 'probes') or shutil.disk_usage(ROOT).free < 12 * 2**30:
        raise ValueError('Missing control seal or insufficient disk')
    direct = VARIANTS[arm]
    reference = 'E0' if direct else 'EC'
    lock_selection(dest / 'protocol.json', dict(smoke=smoke, tag=name, arm=arm, parent=ar_ec.SOURCE,
        reference=file_hash(ref / 'probes/DONE.json'), primary_control=reference,
        code=[file_hash(f) for f in (__file__, ar_visibility.__file__, audit_ar_visibility.__file__,
                                      mae_execution.__file__, probes.__file__)],
        selection='Fixed final TRAIN-only epoch; parent all-split unlabeled. Both AR400 and the matched '
                  'continuation must pass the original VAL probe gates; TEST after per-task locks only.',
        history=ar_visibility.RECIPE, direct_decoder=direct))
    ec.execute(cfg)
    ec.verify(cfg)
    exposure = check_exposure(root / arm, ref / reference, smoke)
    path = source(name, arm)
    payload = torch.load(path, map_location='cpu', weights_only=False)
    protocol = payload['config']['pretraining_data_protocol']
    if (protocol['history_visibility'] != ar_visibility.RECIPE
            or (protocol['decoder_context'] == 'original') != direct):
        raise ValueError('Wrong exposure or decoder mode')
    del payload
    mechanism = history_panel(cfg, path, arm)
    write_json(dest / 'mechanism.json', dict(mechanism, exposure=exposure, source=file_hash(path)))
    torch.cuda.empty_cache()
    probes.run(tag, smoke, rolling_sources={arm: path}, reference=ref / 'probes', include_ec=True)
    folder, candidate = root / 'probes', root / 'probes' / arm
    aligned = align(candidate, ref / 'probes')
    if (not verify_done(folder) or read(candidate / 'protocol.json')['source'] != file_hash(path)
            or not smoke and aligned != dict(ef=1279, seg=2576)):
        raise ValueError('Unmatched probe')
    decision = read(folder / 'decision.json')
    write_json(dest / 'decision.json', dict(decision, split='val', primary=reference,
               candidate=bool(decision['meets_' + reference] and decision['meets_AR400'])))
    for src, files in ((root / arm, SSL), (candidate, TRANSFER)):
        for item in files:
            shutil.copyfile(src / item, dest / item)
    shutil.copyfile(candidate / 'protocol.json', dest / 'probe.json')
    if not smoke:
        for item in ['TEST_LOCK.json', 'test_reference.json']:
            shutil.copyfile(folder / item, dest / item)
        shutil.copyfile(candidate / 'test.json', dest / 'test.json')
        if read(dest / 'TEST_LOCK.json')['weights'][arm] != read(dest / 'lock.json'):
            raise ValueError('Mismatched TEST lock')
        report.plot(root, dest / 'training.png', ('E0', arm), ('AR400', 'E0', arm), ref)
    mark_done(dest, common if smoke else formal)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['plan', 'smoke', 'run'])
    parser.add_argument('--tag', required=True, type=safe_name)
    parser.add_argument('--arm', choices=VARIANTS, default='EVisible')
    args = parser.parse_args()
    smoke = args.action == 'smoke'
    cfg = plan(args.tag, args.arm, smoke)
    if args.action == 'plan':
        print(cfg['run'], cfg['training'], cfg['stages'])
        return
    dest = ROOT / 'result' / cfg['run']['tag']
    with run_lock(dest):
        if not verify_done(dest):
            run(args.tag, args.arm, smoke, dest)
        elif (read(dest / 'protocol.json')['smoke'], read(dest / 'protocol.json')['arm']) != (smoke, args.arm):
            raise ValueError('Tag already used')
        if not smoke:
            archive(dest, FORMAL)


if __name__ == '__main__':
    main()
