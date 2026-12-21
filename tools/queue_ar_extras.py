"""Isolated performance studies; T4 and later require a dedicated, explicit invocation."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tarfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from research_pipeline.artifacts import file_hash, verify_done
from research_pipeline.config import safe_name
from tools.overnight_jr import FS, HERE, Queue

STUDIES = dict(t1=('EShift','EPair'), tseg=('SContrast','SWide'), t3=('Espan','Esize'))
ARMS = dict(STUDIES, t4=('EInside','EContour'), t5=('SFinal','SDist'), t6=('T6',), t7=('EFOV',),
            t8=('T8',), t9=('T9',), t10=('T10',), t11=('T11',), t12=('T12',))


def verify(root, study):
    if not verify_done(root):
        raise ValueError('Missing completion seal')
    seal = json.loads((root/'DONE.json').read_text())
    required = {'TEST_LOCK.json','val.json','test.json','decision.json','training.png'}
    lock = json.loads((root/'TEST_LOCK.json').read_text())
    names = set(lock.get('heads',lock.get('arms',{})))
    if study=='t6' and len(lock.get('T6',''))==64 and set(lock.get('fitted',{}))=={'JO2','JOD','JA','JF'}:
        names = {'T6'}
    if study=='t7' and set(lock.get('weights',{}).get('EFOV',{}))=={'ef','seg'}:
        names = set(lock['weights'])
    if study=='t8' and len(lock.get('T8',''))==64 and set(lock.get('fitted',{}))=={'Mean6','JOD','JA','JF'}:
        names = {'T8'}
        required.update(['Mean6.json','initial_val.json'])
    if study=='t9' and len(lock.get('T9',''))==64 and set(lock.get('fitted',{}))=={'PairJO','JOD','JA','JF'}:
        names = {'T9'}
        required.update(['PairJO.json','val_windows.json'])
    if study=='t10' and len(lock.get('T10',''))==64 and set(lock.get('fitted',{}))=={'T6_mean','JOD','T6_JA','JF'}:
        names = {'T10'}
        required.update(['features.json','val_ef.csv','val_seg.csv'])
    if study=='t11' and len(lock.get('T11',''))==64 and set(lock.get('fitted',{}))=={'Mean6','JOD','JA','JF'}:
        names = {'T11'}
        required.update(['Mean6.json','initial_val.json','val_ef.csv','val_seg.csv'])
    if study=='t12' and len(lock.get('T12',''))==64 and set(lock.get('fitted',{}))=={'ShiftJO','JOD','JA','JF'}:
        names = {'T12'}
        required.update(['C.csv','C.json','C.png','ShiftJO.json','val_ef.csv','val_seg.csv'])
    if not required.issubset(seal) or names != set(ARMS[study]):
        raise ValueError('Incomplete official endpoints')
    path = root.parent/(root.name+'_pure.tgz')
    expected = dict(seal, **{'DONE.json': file_hash(root/'DONE.json')})
    with tarfile.open(path,'r:gz') as tar:
        if sorted(tar.getnames()) != sorted(expected):
            raise ValueError('Unexpected archive content')
        for m in tar:
            if not m.isfile() or hashlib.sha256(tar.extractfile(m).read()).hexdigest() != expected[m.name]:
                raise ValueError('Tampered archive')
    return dict(archive=str(path), sha256=file_hash(path), end_seal=expected['DONE.json'])


class Extras(Queue):
    def __init__(self, suffix, gpu, studies):
        jobs = []
        for study in studies:
            runner = 'run_ar_'+study+'.py'
            jobs.append(dict(tag=safe_name('ar_'+study+'_'+suffix), cwd=str(HERE),
                             runner=runner, report=runner, study=study))
        super().__init__(dict(jobs=jobs, parents=[], files={}, gpu=gpu))

    def job(self, task):
        self.name = task['tag']
        study = task['study']
        root = FS/('outputs_ar_'+study)/'result'/self.name
        for mode in ('smoke','run'):
            folder = root.with_name(self.name+'_smoke') if mode == 'smoke' else root
            if not verify_done(folder) or (mode == 'run' and not (root.parent/(self.name+'_pure.tgz')).exists()):
                self.launch(task, ['tools/'+task['runner'], mode, '--tag', self.name], mode)
            if not verify_done(folder) or json.loads((folder/'protocol.json').read_text())['smoke'] != (mode=='smoke'):
                raise ValueError('Inconsistent mode or missing completion seal')
        self.note('sealed', **verify(root, study))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suffix', required=True, type=safe_name)
    parser.add_argument('--gpu', required=True)
    parser.add_argument('--check', action='store_true')
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--from-study', choices=STUDIES, default='t1')
    modes.add_argument('--t4-only', action='store_true')
    modes.add_argument('--t5-only', action='store_true')
    modes.add_argument('--t6-only', action='store_true')
    modes.add_argument('--t7-only', action='store_true')
    modes.add_argument('--t8-only', action='store_true')
    modes.add_argument('--t9-only', action='store_true')
    modes.add_argument('--t10-only', action='store_true')
    modes.add_argument('--t11-only', action='store_true')
    modes.add_argument('--t12-only', action='store_true')
    opt = parser.parse_args()
    studies = list(STUDIES)
    selected = [k for k in ARMS if k not in STUDIES and getattr(opt,k+'_only')] or studies[studies.index(opt.from_study):]
    q = Extras(opt.suffix, opt.gpu, selected)
    if opt.check:
        print(q.preflight(), q.plan['jobs'])
    else:
        q.run()
