"""Offline TED development matching for P1/P2; never downloads or inspects TEST masks."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np

from research_pipeline.artifacts import write_json
from tools.crmae_figure_atlas import DEFAULT, opaque
from tools.prepare_ted_atlas import load_camus, match_endpoints, read_cfg, resize


def opposite(area, es, fps):
    """Closest equal-area observations with independently opposite central slopes."""
    amplitude=float(area[0]-area[es])
    if amplitude<=0: return None
    radius=2
    slope=(area[2*radius:]-area[:-2*radius])*fps/(2*radius*amplitude)
    a=[i for i in range(radius,es-radius+1) if slope[i-radius]<-.2]
    b=[i for i in range(es+radius,len(area)-radius) if slope[i-radius]>.2]
    pairs=[(abs(area[i]-area[j])/amplitude,i,j) for i in a for j in b]
    if not pairs: return None
    gap,i,j=min(pairs)
    if gap>.05: return None
    return dict(early=i,late=j,gap_fraction=float(gap),early_rate=float(slope[i-radius]),late_rate=float(slope[j-radius]))


def main():
    import SimpleITK as sitk
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ted-root',type=Path,default=Path('G:/SRTP/dataset/TED/_direct_batch/database'))
    p.add_argument('--camus-root',type=Path,default=Path('G:/SRTP/dataset/CAMUS'))
    p.add_argument('--output',type=Path,default=DEFAULT)
    args=p.parse_args()
    names, refs, rates, _=load_camus(args.camus_root)
    splitdir=args.camus_root/'database_split'
    subset={p:s.upper() for s in ('training','validation') for p in (splitdir/f'subgroup_{s}.txt').read_text().split()}
    attempts,series,examples,seen=[],[],[],set()
    for number in range(1,26):
        folder=f'patient{number:03d}'
        base=args.ted_root/folder/f'{folder}_4CH_'
        row=dict(ted_index=number,status='missing')
        try:
            cfg,im,ref=[Path(str(base)+s) for s in ('info.cfg','sequence.mhd','sequence_gt.mhd')]
            if not cfg.is_file() or not im.is_file() or not ref.is_file():
                attempts.append(row);continue
            meta=read_cfg(cfg); ed,es,n=int(meta['ED'])-1,int(meta['ES'])-1,int(meta['NbFrame'])
            image=sitk.ReadImage(str(im)); v=sitk.GetArrayViewFromImage(image)
            if v.ndim!=3 or ed!=0 or not 0<es<n-2 or n!=len(v):
                raise ValueError('imaging dimension, phase order or declared length disagrees')
            row.update(frames=n,ed=ed,es=es,post_es=n-es-1)
            idx,sim,gap=match_endpoints(v[ed],v[es],refs)
            row.update(score=sim,margin=gap)
            if sim<.995 or gap<.005 or names[idx] in seen:
                row['status']='not_unique_development_match';attempts.append(row);continue
            # No label payload is opened before the strict two-endpoint development match.
            gt=sitk.ReadImage(str(ref)); labels=sitk.GetArrayViewFromImage(gt); mask=labels==1
            if v.shape!=mask.shape or not np.allclose(image.GetSpacing()[:2],gt.GetSpacing()[:2]) or not mask.any(axis=(1,2)).all():
                raise ValueError('frame geometry mismatch or empty LV cavity frame')
            sx,sy=image.GetSpacing()[:2]
            area=mask.sum(axis=(1,2))*sx*sy
            amp=area[0]-area[es]; tail=(area[-1]-area[es])/amp if amp>0 else None
            row.update(case=opaque(names[idx]),split=subset[names[idx]],fps=rates[idx],last_recovery_fraction=tail,
                       full_cycle_usable=bool(tail is not None and .8<=tail<=1.2))
            seen.add(names[idx]); row['status']='accepted'
            pair=opposite(area,es,rates[idx]) if row['full_cycle_usable'] else None
            series.append(dict(case=row['case'],split=row['split'],fps=rates[idx],frames=n,es=es,
                               area_mm2=area.tolist(),full_cycle_usable=row['full_cycle_usable'],opposite=pair))
            if pair is not None:
                ix=(pair['early'],pair['late']); frames=np.stack([resize(v[i],112) for i in ix]); masks=np.stack([resize(mask[i],112,0) for i in ix])
                examples.append(dict(case=row['case'],frames=frames.round().clip(0,255).astype('uint8').tolist(),
                                     masks=masks.astype('uint8').tolist(),**pair))
        except (RuntimeError,ValueError,FileNotFoundError) as e:
            # Stable reason only; never publish a patient-labelled source path.
            row['status']='rejected';row['error_type']=type(e).__name__
        attempts.append(row)
        print('TED',number,row['status'],flush=True)
    example=min(examples,key=lambda r:r['case']) if examples else None
    write_json(args.output/'probe_ted.json',dict(attempts=attempts,series=series,example=example,
        match=dict(min_score=.995,min_margin=.005,images='CAMUS TRAIN/VAL A4C ED and ES only, identical orientation transform'),
        scope='First 25 candidate folders, observed one cycle, eight manual anchors and remaining interpolated/reviewed reference per data source'))


if __name__=='__main__': main()
