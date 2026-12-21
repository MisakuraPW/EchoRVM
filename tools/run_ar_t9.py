"""T9: change only the within-case TRAIN EF supervision of the original JO trajectory."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from research_pipeline import ar_t9 as pair
from research_pipeline.artifacts import file_hash, run_lock, verify_done
from research_pipeline.config import safe_name, validate
from tools import run_ar_t6 as shared
from tools.run_patch8_stage_a import lock_selection, read

ROOT = shared.ROOT.with_name('outputs_ar_t9')
COMMON = [k for k in shared.COMMON if k!='JO2.json']+['PairJO.json']
FORMAL = COMMON+[k for k in shared.FORMAL if k not in shared.COMMON]+['val_windows.json']


def plan(tag,smoke):
    cfg,p = shared.plan(tag,smoke)
    cfg['run']['root'] = str(ROOT.with_name('outputs_ar_t9_joint'))
    cfg['adapter'] = 'research_pipeline.ar_t9:build'
    p['code'].extend([file_hash(__file__),file_hash(pair.__file__)])
    p['rule'] = ('Original JO shifts and A4 only. TRAIN patient-normalized L1: 2 for both distinct traces '
                 'inside [end-64,end), 1 otherwise. No change to evaluation. Minimum natural VAL J, '
                 'fixed cycle average then refit JOD/JA/JF. One final system.')
    p['gate'] += ' Also withhold if other VAL times outside the first pair coverage or uncovered times regress.'
    return validate(cfg),p


def check_windows(dest,decision):
    ef = shared.jm.table(dest/'val_ef.csv')
    seg = shared.jm.table(dest/'val_seg.csv')
    observations = pair.diagnostics(ef,seg)
    if (len(ef)!=9839 or any(observations[k]['reads']+observations[j]['reads']!=len(ef)
                              for k,j in [('covered','not_covered'),('first_covered','other')])):
        raise ValueError('Incomplete post hoc VAL partition')
    lock_selection(dest/'val_windows.json',observations)
    decision['no_tradeoff'] = all(observations[k]['delta_pp']<=0 for k in ('not_covered','other'))
    decision['candidate'] &= decision['no_tradeoff']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['plan','smoke','run'])
    parser.add_argument('--tag',required=True,type=safe_name)
    args = parser.parse_args()
    smoke = args.action=='smoke'
    cfg,p = plan(args.tag,smoke)
    if args.action=='plan':
        print(p)
        return
    dest,ckpt = ROOT/'result'/p['tag'],ROOT/'ckpt'/p['tag']
    ckpt.mkdir(parents=True,exist_ok=True)
    with run_lock(dest):
        if not verify_done(dest):
            lock_selection(dest/'protocol.json',p)
            exp,initial,origin = shared.joint(cfg,p,dest,ckpt,check_exposure=pair.verify_exposure,base='PairJO')
            shared.finish(exp,initial,cfg,p,origin,dest,ckpt,arm='T9',base='PairJO',
                          common=COMMON,formal=FORMAL,val_check=check_windows)
        elif read(dest/'protocol.json')!=p:
            raise ValueError('Different sealed study')
        if not smoke:
            shared.archive(dest,FORMAL)


if __name__=='__main__':
    main()
