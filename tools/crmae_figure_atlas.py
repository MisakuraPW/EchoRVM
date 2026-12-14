"""Reproducible CRMAE development-only figure atlas from local evidence."""

import argparse
import csv
import gzip
import hashlib
from html import escape
import json
from pathlib import Path
import shutil
import sys
import zipfile

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import detrend, find_peaks

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT/'outputs'/'crmae_figure_atlas_v1'
PAIR = 'ar_ef_pairing_20261125_download/ef_pair_20261125/ef_pairing/e0_val'
GEOM = 'ar_ef_geometry_20261125_download/ef_geom_20261125/val'
OLD = 'dynamic_refinement_20261008_analysis/result/temporal_pool/ef'
SEED = 20415
COLORS = ('#0072B2', '#D55E00', '#007A58', '#74469C')


def read_csv(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def load_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def opaque(value):
    return hashlib.sha256(('crmae-development-v1/'+str(value)).encode()).hexdigest()[:16]


def development(root):
    # The official mixed metadata file is streamed; only selected split identity and FPS survive.
    with (root/'FileList.csv').open(encoding='utf-8-sig',newline='') as f:
        rows = {r['FileName']:dict(Split=r['Split'].upper(),FPS=r['FPS']) for r in csv.DictReader(f)
                if r['Split'].upper() in {'TRAIN','VAL'}}
    counts = {Path(r['filename']).stem:int(r['frame_count']) for r in read_csv(root/'Videos_frame_counts.csv')
              if Path(r['filename']).stem in rows}
    if not rows or not counts:
        raise ValueError('Development counts are missing')
    return rows,counts


def read_video(path):
    cap = cv2.VideoCapture(str(path))
    frames = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            gray = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
            if gray.shape!=(112,112):
                raise ValueError('Expected native EchoNet geometry')
            frames.append(gray)
    finally:
        cap.release()
    if not frames:
        raise ValueError(f'No readable frames in {path.name}')
    return np.stack(frames)


def ci(values):
    v = np.asarray(values,dtype=float)
    rng = np.random.default_rng(SEED)
    means = [v[rng.integers(len(v),size=len(v))].mean() for _ in range(1000)]
    return dict(mean=float(v.mean()),low=float(np.quantile(means,.025)),high=float(np.quantile(means,.975)),n=len(v))


def periodicity(video, fps):
    reduced = np.stack([cv2.resize(f,(24,24),interpolation=cv2.INTER_AREA) for f in video])
    x = reduced[:,3:22,4:20].reshape(len(video),-1).astype(float)
    x -= x.mean(1,keepdims=True)
    x = detrend(x,axis=0)
    scale = np.linalg.norm(x,axis=1,keepdims=True)
    x /= np.maximum(scale,1e-8)
    hi = min(round(1.6*fps),(len(x)-1)//2)
    lo = max(2,round(.36*fps))
    if hi<=lo+2:
        return None,None,None
    lag = np.arange(1,hi+1)
    vals = np.array([(x[:-k]*x[k:]).sum(-1).mean() for k in lag])
    peaks,_ = find_peaks(vals,prominence=.08)
    found = [p for p in peaks if lag[p]>=lo and vals[p]>=.25]
    selected = min((p for p in found if vals[p]>=max(vals[q] for q in found)-.1),default=None) if found else None
    return (int(lag[selected]) if selected is not None else None),lag,vals


def cycles(area, fps, native_step=2):
    """Full max-to-max area proxy cycles strictly inside one contiguous run."""
    from scipy.ndimage import median_filter
    values = median_filter(np.asarray(area,dtype=float),size=3,mode='nearest')
    if len(values)<5 or np.percentile(values,90)-np.percentile(values,10)<=0:
        return []
    peaks,_ = find_peaks(values,distance=max(2,round(.36*fps/native_step)),
                         prominence=.16*(np.percentile(values,90)-np.percentile(values,10)))
    out = []
    for i,j in zip(peaks[:-1],peaks[1:]):
        if not .36<=(j-i)*native_step/fps<=1.6 or values[i]<=0:
            continue
        low = i+int(values[i:j+1].argmin())
        if i<low<j and values[low]<min(values[i],values[j]):
            out.append(dict(start=int(i),end=int(j),low=int(low),duration=(j-i)*native_step/fps,
                            max_area=float(values[i]),min_area=float(values[low]),
                            shortening=float(1-values[low]/values[i])))
    return out


class Atlas:
    def __init__(self,out):
        self.out = out
        (out/'figures').mkdir(parents=True,exist_ok=True)
        (out/'data').mkdir(exist_ok=True)
        self.notes = []

    def table(self,name,rows):
        rows = list(rows)
        with (self.out/'data'/f'{name}.csv').open('w',encoding='utf-8',newline='') as f:
            if rows:
                w = csv.DictWriter(f,fieldnames=sorted({k for row in rows for k in row}))
                w.writeheader(); w.writerows(rows)

    def figure(self,code,title,sources,note,fig=None):
        if fig is not None:
            for ext in ('png','svg'):
                fig.savefig(self.out/'figures'/f'{code}.{ext}',dpi=165)
            plt.close(fig)
        self.notes.append(dict(id=code,title=title,sources=sources,note=note,drawn=fig is not None))

    def finish(self):
        (self.out/'figure_index.json').write_text(json.dumps(self.notes,ensure_ascii=False,indent=2),encoding='utf-8')
        text = ['# CRMAE exploratory atlas v1', '', 'Development evidence only; no TEST outputs/labels used. Figures are not paper-ready.']
        cards=[]
        contents=[]
        for x in sorted(self.notes,key=lambda x:int(x['id'][1:3])):
            code,title,src,note,drawn = (x[k] for k in ('id','title','sources','note','drawn'))
            ext=x.get('extension','png')
            text += [f'## {code} {title}',note,f'Source: `{src}`',f'[Figure](figures/{code}.{ext})' if drawn else 'Not run; no simulated result.', '']
            pic = f'<img alt="{escape(title)}" src="figures/{code}.{ext}">' if drawn else '<p><strong>Not run</strong></p>'
            files = sorted((self.out/'data').glob(f'P{int(code[1:3])}_*'))
            links = ' | '.join(f'<a href="data/{escape(p.name)}">{escape(p.name)}</a>' for p in files if p.stat().st_size)
            links = f'<p>Related source tables: {links}</p>' if links else ''
            contents.append(f'<a href="#{code}">{code}</a>')
            cards.append(f'<section id="{code}"><h2>{code} · {escape(title)}</h2><p>{escape(note)}</p>{pic}'
                         f'<p><code>{escape(src)}</code></p>{links}</section>')
        (self.out/'README.md').write_text('\n'.join(text),encoding='utf-8')
        (self.out/'index.html').write_text('<!doctype html><html lang="en"><meta charset="utf-8"><title>CRMAE atlas v1</title>'
            '<style>body{font:16px system-ui;margin:2rem auto;padding:0 1rem;max-width:1050px;color:#17252d}img{max-width:100%;height:auto}'
            'section{border-top:1px solid #ddd;margin:2rem 0}code{overflow-wrap:anywhere}</style>'
            '<h1>CRMAE exploratory atlas v1</h1><p>Development evidence only. No TEST results used.</p>'
            '<p><a href="README.md">Figure notes</a> | <a href="figure_index.json">Source index</a></p>'
            '<nav aria-label="Figure index">'+' | '.join(contents)+'</nav>'+''.join(cards)+'</html>',encoding='utf-8')


def population(atlas,root,rows,counts,limit):
    pop = [dict(case=opaque(p),split=r['Split'],frames=counts[p],fps=float(r['FPS']),
                seconds=(counts[p]-1)/float(r['FPS'])) for p,r in rows.items() if p in counts and float(r['FPS'])>0]
    atlas.table('P3_population',pop)
    vals = sorted((p for p in counts if rows[p]['Split']=='VAL' and counts[p]>=64),key=opaque)
    pairs, failures, examples = [],[],[]
    for p in vals[:limit]:
        try:
            x = read_video(root/'Videos'/f'{p}.avi'); fps=float(rows[p]['FPS'])
            if len(x)!=counts[p]:
                raise ValueError('decoded frame count differs from inventory')
            period,lags,score = periodicity(x,fps)
            pairs.append(dict(case=opaque(p),frames=len(x),fps=fps,seconds=(len(x)-1)/fps,lag_frames=period,
                              nominal_intervals=(len(x)-1)//period if period else None))
            if period:
                examples.append((p,len(x)//period,period))
        except (ValueError,OSError) as e:
            failures.append(dict(case=opaque(p),reason=str(e).replace(p,opaque(p))))
    atlas.table('P3_periodicity',pairs); atlas.table('P3_excluded',failures)
    chosen = sorted(examples,key=lambda x:(-x[1],opaque(x[0])))[:3]
    fig,axes=plt.subplots(2,2,figsize=(10,6),layout='constrained')
    for i,split in enumerate(('TRAIN','VAL')):
        v=[r['seconds'] for r in pop if r['split']==split]
        if v:
            axes[0,0].hist(v,bins=np.geomspace(.15,max(q['seconds'] for q in pop)+.1,29),histtype='step',density=True,label=f'{split} n={len(v)}',color=COLORS[i]); axes[0,0].set_xscale('log')
    axes[0,0].set(xlabel='Continuous duration (s)',ylabel='Density');axes[0,0].legend()
    for ax,(p,_,period) in zip(axes.flat[1:],chosen):
        x=read_video(root/'Videos'/f'{p}.avi'); fps=float(rows[p]['FPS'])
        # Fixed central vertical line: no per-case repositioning or compositing.
        ax.imshow(x[:,16:109,56].T,cmap='gray',aspect='auto',interpolation='nearest',extent=(0,(len(x)-1)/fps,109,16),vmin=0,vmax=255)
        ax.set(title=f'{opaque(p)[:8]} | {fps:g} FPS | proxy lag {period/fps:.2f}s',xlabel='Seconds',ylabel='Native row at x=56')
        atlas.table('P3_line_'+opaque(p),[dict(frame=i,time_s=i/fps,**{f'row_{y}':v for y,v in enumerate(frame,16)}) for i,frame in enumerate(x[:,16:109,56])])
    for ax in list(axes.flat)[1+len(chosen):]: ax.set_axis_off()
    atlas.figure('P03','Continuous cine and periodic appearance','EchoNet FileList, Videos_frame_counts, local VAL AVIs',
                 f'{len(pop)} development durations; {len(pairs)}/{min(limit,len(vals))} sampled VAL videos decoded, {len(examples)} passed the fixed autocorrelation proxy. '
                 'Intervals at proxy lag are not annotated beats; examples rank by available nominal repetitions, not task performance.',fig)
    (atlas.out/'data'/'P3_probe_cases.json').write_text(json.dumps([opaque(x[0]) for x in chosen]),encoding='utf-8')
    fig,ax=plt.subplots(1,3,figsize=(10,3.5),layout='constrained')
    ax[0].hist([z['fps'] for z in pop if z['split']=='VAL'],bins=np.arange(14,132,4),color=COLORS[0]);ax[0].set(xlabel='FPS (VAL)',ylabel='Patients')
    ax[1].hist([[1000*(n-1)/z['fps'] for z in pop if z['split']=='VAL'] for n in (16,64)],bins=24,label=['L16','W64'],histtype='step',color=COLORS[:2]);ax[1].set(xlabel='Physical span (ms)',ylabel='Patients');ax[1].legend()
    bins=np.arange(max([z['nominal_intervals'] or 0 for z in pairs]+[1])+2)-.5
    ax[2].hist([z['nominal_intervals'] for z in pairs if z['nominal_intervals'] is not None],bins=bins,color=COLORS[2]);ax[2].set(xlabel='Intervals at detected appearance lag',ylabel='Passing VAL cases')
    atlas.figure('P03b','Sampling and observed time at matched frame counts','Same cohort as P03; source-frame span is (N-1)/FPS',
                 'Frequency and duration are observed metadata; number of intervals is an image-derived availability proxy conditional on passing autocorrelation.',fig)


def endpoint(atlas,sources,rows,counts):
    src = sources/'phenomenon_atlas_20261117'/'echo_measurements.json.gz'
    by_hash = {hashlib.sha256(p.encode()).hexdigest()[:16]:p for p in rows}
    with gzip.open(src,'rt',encoding='utf-8') as f:
        ref=json.load(f)['metadata']
    results=[]
    for r in ref:
        p=by_hash.get(r['case']); ed,es=r['ed'],r['es']
        if r['split']!='VAL' or p not in counts or not 0<=ed<es<counts[p] or counts[p]<64: continue
        starts=np.arange(counts[p]-63); a=ed-starts; b=es-starts; both=(a>=0)&(b<64)
        same=both & (a//16==b//16)
        results.append(dict(case=opaque(p),gap_frames=es-ed,gap_ms=1000*(es-ed)/r['fps'],fps=r['fps'],
                            starts=len(starts),both=float(both.mean()),same=float(same.mean()),cross=float((both&~same).mean())))
    atlas.table('P5_endpoints',results)
    fig,ax=plt.subplots(1,2,figsize=(9,3.5),layout='constrained')
    ax[0].scatter([r['gap_frames'] for r in results],[r['gap_ms'] for r in results],s=9,alpha=.27,color=COLORS[0]);ax[0].set(xlabel='Oriented ED to ES (frames)',ylabel='ED to ES (ms)')
    q=[np.mean([r[k] for r in results]) for k in ('same','cross')];ax[1].bar(['Same L16','Cross L16','Not both'],[q[0],q[1],1-sum(q)],color=COLORS[:3]);ax[1].set(ylabel='Mean within-case W64 probability',ylim=(0,1))
    atlas.figure('P05','Actual endpoint timing and clip coverage',str(src),f'VAL n={len(results)} with oriented ED before ES and real W64. Uniform over starts within case; equal-case average. Uncovered means this labeled pair only.',fig)


def coverage(starts,width=64):
    intervals=sorted((s,s+width) for s in starts)
    total=0; end=-1
    for a,b in intervals:
        total+=max(0,b-max(a,end));end=max(end,b)
    return total


def ordered_spread(starts):
    center=(min(starts)+max(starts))/2
    out=[min(starts,key=lambda s:(abs(s-center),s))]
    while len(out)<len(starts):
        out.append(min(set(starts)-set(out),key=lambda s:(-coverage(out+[s]),-min(abs(o-s) for o in out),s)))
    return out


def ef_windows(atlas,sources,metadata):
    path=sources/PAIR
    s=read_csv(path/'single_windows.csv'); f=read_csv(path/'five_windows.csv')
    singles={r['patient']:r for r in s}; groups={}
    if len(singles)!=len(s): raise ValueError('Expected one original single estimate per case')
    for r in f:
        p=r['patient']; start=int(r['recent_start']); ref=singles[p]
        if metadata[p]['Split']!='VAL' or (r['target'],r['fps'])!=(ref['target'],ref['fps']): raise ValueError('EF window cohort or target mismatch')
        w=groups.setdefault(p,{})
        if start in w: raise ValueError('Repeated source start')
        w[start]=float(r['prediction'])
    if set(singles)!=set(groups): raise ValueError('EF full window populations are mismatched')
    patient, detail, paired, ladder = [],[],[],[]
    for p,w in groups.items():
        ref=singles[p]; y=float(ref['target']); seq=ordered_spread(w); a=seq[0]; fps=float(ref['fps'])
        case=opaque(p); ys=list(w.values()); n=len(w)
        patient.append(dict(case=case,distinct_windows=n,overlap_adjusted_frames=coverage(w),unique_tubelet_pairs=len({(i,i+1) for k in w for i in range(k,k+64,2)}),
                            unique_exposure_seconds=coverage(w)/fps,first_to_last_elapsed_s=(max(w)+63-min(w))/fps,
                            within_case_sd=float(np.std(ys)),range_pp=max(ys)-min(ys),single_abs=abs(float(ref['prediction'])-y),five_abs=abs(np.mean(ys)-y)))
        detail.extend(dict(case=case,start=k,prediction=v,ef=y,fps=fps) for k,v in sorted(w.items()))
        if n>=3:
            b=min(set(w)-{a},key=lambda k:(abs(k-a),k)); c=min(set(w)-{a},key=lambda k:(-abs(k-a),k))
            if abs(c-a)>abs(b-a):
                paired.append(dict(case=case,anchor=a,near=b,far=c,near_abs=abs((w[a]+w[b])/2-y),far_abs=abs((w[a]+w[c])/2-y),
                                   near_new=coverage([a,b])-64,far_new=coverage([a,c])-64,near_gap_s=abs(b-a)/fps,far_gap_s=abs(c-a)/fps))
        if n==5:
            for k in range(1,6):
                chosen=seq[:k];ladder.append(dict(case=case,k=k,abs_error=abs(np.mean([w[j] for j in chosen])-y),unique_frames=coverage(chosen),
                                                starts=' '.join(map(str,chosen))))
    for name,values in [('cases',patient),('windows',detail),('near_far',paired),('cumulative',ladder)]: atlas.table('P6_'+name,values)
    fig,ax=plt.subplots(2,2,figsize=(10,7),layout='constrained')
    ax[0,0].hist([r['overlap_adjusted_frames'] for r in patient],bins=33,color=COLORS[0]);ax[0,0].set(xlabel='Distinct real frames across stored windows',ylabel='Patients')
    ax[0,1].scatter([r['within_case_sd'] for r in patient],[r['five_abs'] for r in patient],s=9,alpha=.3,color=COLORS[0]);ax[0,1].set(xlabel='Per-patient window prediction SD (pp)',ylabel='Aggregated absolute EF error (pp)')
    agg=[ci([r['abs_error'] for r in ladder if r['k']==k]) for k in range(1,6)]
    mu=[r['mean'] for r in agg];ax[1,0].errorbar(range(1,6),mu,[[r['mean']-r['low'] for r in agg],[r['high']-r['mean'] for r in agg]],marker='o',capsize=4);ax[1,0].set(xlabel='Independent windows averaged',ylabel='MAE (pp)',xticks=range(1,6),title=f'Fixed n={agg[0]["n"]} patients')
    pair=ci([r['far_abs']-r['near_abs'] for r in paired]);ax[1,1].hist([r['far_abs']-r['near_abs'] for r in paired],bins=35,color=COLORS[2]);ax[1,1].axvline(0,color='k');ax[1,1].set(xlabel='Far minus near, absolute EF error (pp)',ylabel='Patients')
    sealed=load_json(path/'summary.json')['metrics']
    for k,v in [('single','single_abs'),('five','five_abs')]:
        if abs(np.mean([r[v] for r in patient])-sealed[k]['mae_pp'])>1e-9:
            raise ValueError('Per-window evidence does not reproduce sealed E0 MAE')
    original=ci([r['five_abs']-r['single_abs'] for r in patient])
    (atlas.out/'data'/'P6_summary.json').write_text(json.dumps(dict(original_delta=original,far_minus_near=pair,cumulative=agg)),encoding='utf-8')
    atlas.figure('P06','Independent-window EF evidence and overlap',str(path),f'Matched E0 VAL n={len(patient)}. Original five minus original single: {original["mean"]:+.3f} pp. Equal-count anchored two-window far minus near: {pair["mean"]:+.3f} [{pair["low"]:+.3f},{pair["high"]:+.3f}], n={pair["n"]}, patient bootstrap 95%. Unions count source frames once (pair identities track tubelets separately). Aggregation does not carry S.',fig)


def geometry(atlas,sources,metadata):
    path=sources/GEOM/'areas'
    traces={}
    for f in sorted(path.glob('area_*.json')):
        for r in load_json(f)['rows']:
            p=r['patient']
            if metadata[p]['Split']!='VAL' or len(r['area'])!=32:
                raise ValueError('Expected VAL W64 with 32 native tubelets')
            k=(p,int(r['start']))
            if k in traces: raise ValueError('Duplicate geometry window')
            traces[k]=r
    one, pair, cover = {},{},{}
    for (p,start),r in sorted(traces.items()):
        c=cycles(r['area'],r['fps']); cover[p]=max(cover.get(p,0),len(c))
        if len(c)>=1: one.setdefault(p,(start,c[0]))
        if len(c)>=2:
            a,b=c[:2]
            pair.setdefault(p,dict(case=opaque(p),start=start,cycle1_area=a['max_area'],cycle2_area=b['max_area'],
                                   abs_max_difference=abs(b['max_area']-a['max_area']),
                                   abs_shortening_difference=abs(b['shortening']-a['shortening'])))
    atlas.table('P4_window_coverage',[dict(case=opaque(k),max_complete_cycles=n) for k,n in cover.items()])
    atlas.table('P4_window_matched_cycles',pair.values())
    probes=atlas.out/'probe_geometry.json'; cines=load_json(probes) if probes.exists() else []
    dense_rows, dense_pairs = [],[]
    fig,ax=plt.subplots(2,2,figsize=(10,7),layout='constrained')
    axes=list(ax.flat)
    for axis,r in zip(axes,cines):
        v=np.array(r['area']); fps=r['fps']; t=(2*np.arange(len(v))+.5)/fps
        axis.plot(t,v,color=COLORS[0],lw=1.4)
        c=cycles(v,fps); positions=sorted({x[k] for x in c for k in ('start','low','end')})
        axis.scatter(t[positions],v[positions],s=14,color=COLORS[1])
        axis.set(title=f'{r["case"][:8]} | {len(c)} complete proxy cycles',xlabel='Time (s)',ylabel='Predicted area (px)')
        dense_rows.extend(dict(case=r['case'],tubelet=i,source_frame_start=2*i,time_s=t[i],area_px=int(z),confidence=r['confidence'][i]) for i,z in enumerate(v))
        for i,(a,b) in enumerate(zip(c[:-1],c[1:])):
            if a['end']!=b['start']: continue
            phase=np.linspace(0,1,21)
            x,y=[np.interp(phase,np.linspace(0,1,r['end']-r['start']+1),v[r['start']:r['end']+1]) for r in (a,b)]
            dense_pairs.extend(dict(case=r['case'],pair=i,phase=t,first_px=f,second_px=g,abs_diff_px=abs(g-f)) for t,f,g in zip(phase,x,y))
    for axis in axes[len(cines):3]: axis.set_axis_off()
    ax[1,1].bar(['Any complete','Two in same W64'],[len(one),len(pair)],color=COLORS[:2]);ax[1,1].set(ylabel='Patients',title=f'Archived W64s: n={len(cover)} VAL')
    atlas.table('P4_continuous_area',dense_rows); atlas.table('P4_continuous_phase_pairs',dense_pairs)
    atlas.figure('P04','Continuous predicted area and multi-cycle support',f'{path}; local seg48 probe_geometry.json',
                 f'{len(cines)} uninterrupted local cines; {len(traces)} independent W64 observations over {len(cover)} patients. '
                 f'{len(pair)} patients have two complete detected proxy cycles in at least one W64; one earliest qualifying window per patient. '
                 'Area and peak phase are model proxies, not chamber ground truth, EF, or true beat counts. No overlapping windows stitched, and adjacent tubelet copies are not counted independently.',fig)
    if dense_pairs:
        fig,ax=plt.subplots(1,2,figsize=(9,3.5),layout='constrained')
        d={}
        for r in dense_pairs: d.setdefault(r['case'],[]).append(r)
        for i,(k,v) in enumerate(d.items()):
            phase=np.linspace(0,1,21); fields=[np.mean([q['abs_diff_px'] for q in v if abs(q['phase']-f)<1e-9]) for f in phase]
            ax[0].plot(phase,fields,label=k[:8],color=COLORS[i%4]);
        ax[0].legend(fontsize=8);ax[0].set(xlabel='Same estimated phase within each cycle',ylabel='Mean absolute predicted area gap (px)')
        ax[1].hist([r['abs_max_difference'] for r in pair.values()],bins=12,color=COLORS[0]);ax[1].set(xlabel='Proxy peak area difference (px)',ylabel='Patients',title=f'Paired inside one W64, n={len(pair)}')
        atlas.figure('P04c','Paired geometry proxies at corresponding phases','Local seg48 continuous inference and independent archived W64s',
                     'Phase normalized within two adjacent detected area cycles; interpolation only to compare phase, not extra acquisition frames. '
                     'The right panel uses separate within-window pairs, one per patient. Neither panel is beat-wise clinical ground truth.',fig)


def histories(atlas,sources):
    p=atlas.out/'probe_history.json'
    if p.exists():
        data=load_json(p); rows=data['rows'];atlas.table('P9_AR_sameW64',rows)
        tiers=(0,16,32,64,128); common=[r for r in rows if r['common']]
        by={(r['case'],r['h'],r['kind']):r for r in rows}; h0={r['case']:r for r in rows if r['h']==0}
        table=[]
        quality_cut=float(np.median([r['central_gradient'] for r in h0.values()]))
        for h in tiers:
            for kind in ('real','repeat'):
                cohort=[r for r in rows if r['h']==h and r['kind']==kind]
                levels=(('tier',cohort),('common',[r for r in cohort if r['common']]),
                        ('lower_gradient',[r for r in cohort if r['central_gradient']<quality_cut]),
                        ('higher_gradient',[r for r in cohort if r['central_gradient']>=quality_cut]))
                for key,subset in levels:
                    if not subset: continue
                    vals=[r['abs_error']-h0[r['case']]['abs_error'] for r in subset]
                    table.append(dict(h=h,kind=kind,population=key,**ci(vals)))
        atlas.table('P9_AR_paired',table)
        fig,ax=plt.subplots(1,2,figsize=(10,3.8),layout='constrained')
        for i,kind in enumerate(('real','repeat')):
            subset=[r for r in table if r['population']=='common' and r['kind']==kind]
            if not subset: continue
            ax[0].errorbar([r['h'] for r in subset],[r['mean'] for r in subset],
                           [[r['mean']-r['low'] for r in subset],[r['high']-r['mean'] for r in subset]],
                           marker=('o','s')[i],ls=('-','--')[i],label=kind,color=COLORS[i],capsize=3)
        ax[0].set(xlabel='Additional source positions',ylabel='Paired error minus H0 (pp)');ax[0].axhline(0,color='k',lw=.75);ax[0].legend()
        ax[1].bar([str(h) for h in tiers],[data['eligible'][str(h)] for h in tiers],label='Eligible E0 VAL starts',color=COLORS[0]);ax[1].set(xlabel='Required real prefix frames',ylabel='Patients')
        residual=max(abs(r['prediction']-r['h0_reference']) for r in h0.values())
        atlas.figure('P09','Fixed recent W64, extra true vs repeated history','Local A-R EF21 locked weight + E0 VAL single source starts',
                     f'Common n={data["n_common"]}, additional tier counts and central-gradient strata in CSV. '
                     f'Max CPU/GPU archived H0 replay difference {residual:.3f} pp (current probe FP32, archived batch/precision differ). '
                     'The same target and last W64 are held fixed; a real recurrence and capped FIFO run in every arm. '
                     'Repeat is an explicit negative control, not extra real frames. Gradient split is a crude proxy, not clinical visibility. Small convenience panel, not a population estimate.',fig)
    else:
        atlas.figure('P09','Fixed recent W64 history ladder','Local A-R EF21','Waiting for no-training locked-checkpoint inference (tools/crmae_atlas_probe.py).')
    old=sources/OLD
    arms=['fixed_head_history_0','fixed_head_history_64','history_128_cache','repeat_prefix_cache']
    def keys(r): return (r['patient'],r['recent_start'],r['source_end'],r['target'])
    inputs=[read_csv(old/(n+'.csv')) for n in arms]; tables=[{keys(r):float(r['error']) for r in a} for a in inputs]
    if any(len(a)!=len(t) for a,t in zip(inputs,tables)): raise ValueError('Duplicate legacy history identity')
    shared=sorted(set.intersection(*(set(t) for t in tables))); base=tables[0]
    summary=[]
    # Equal patient weight if any patient contains multiple paired windows.
    rows=[]
    for name,t in zip(arms,tables):
        buckets={}
        for k in shared:
            buckets.setdefault(k[0],[]).append(t[k]-base[k]);rows.append(dict(arm=name,case=opaque(k[0]),recent_start=k[1],end=k[2],delta=t[k]-base[k]))
        summary.append(ci([np.mean(v) for v in buckets.values()]))
    atlas.table('P10_legacy_paired',rows)
    run='ar_joint_20261206'
    with zipfile.ZipFile(sources/f'{run}_download'/f'{run}.zip') as archive:
        swap=json.loads(archive.read('joint_control/val/read_swap.json'))
    fig, ax=plt.subplots(1,3,figsize=(11.5,3.85),layout='constrained')
    x=list(range(len(summary)));y=[r['mean'] for r in summary]
    ax[0].errorbar(x,y,[[r['mean']-r['low'] for r in summary],[r['high']-r['mean'] for r in summary]],fmt='o',capsize=4);ax[0].axhline(0,color='k',lw=.75)
    ax[0].set(xticks=x,xticklabels=['H0','H64','H128','Repeat128'],ylabel='EF delta MAE (pp)',title='Legacy fixed H128 head')
    comp=[]
    for i,(view,mult,unit) in enumerate((('ef_single',1.,'MAE (pp)'),('seg',100.,'Patient Dice (pp)')),1):
        d=swap['pairs'][view];v=[d[k] for k in ('all','intervened')]; y=[r['candidate_minus_reference']*mult for r in v]; ll,hh=zip(*(r['ci95'] for r in v))
        ax[i].errorbar([0,1],y,[[m-l*mult for m,l in zip(y,ll)],[h*mult-m for h,m in zip(hh,y)]],fmt='o',capsize=4,color=COLORS[i]);ax[i].axhline(0,color='k',lw=.75)
        ax[i].set(xticks=[0,1],xticklabels=['All','Read swapped'],title='Joint FT: '+view,ylabel='Swap minus real '+unit)
        comp.extend(dict(view=view,cohort=cohort,observations=d['actual'] if cohort=='intervened' else d['total'],**r) for cohort,r in zip(('all','intervened'),v))
    atlas.table('P10_joint_VAL_read_swap',comp)
    atlas.figure('P10','Historical controls are not interchangeable',f'{old}; {run}.zip: joint_control/val/read_swap.json',
                 f'Left legacy temporal_pool VAL n={summary[0]["n"]}, same fitted H128 head and exact endpoint. Right locked joint VAL reader-only cross-patient S swap. '
                 'Different checkpoints, training and interventions: no pooled effect or no-recurrence comparison. Patient-level intervals.',fig)


def cost(atlas,sources):
    lengths=np.arange(16,513,16); n=196; L=16
    workloads={
        'Global prefix, recomputed':(lengths//2*n)**2,
        'Sliding W64, recomputed':(np.minimum(lengths,64)//2*n)**2,
        'Frame-wise recurrent surrogate':np.full(len(lengths),L*n*n),
        'Clip-Recurrent L16':np.full(len(lengths),(L//2*n)**2),
    }
    fig,ax=plt.subplots(1,2,figsize=(10,3.9),layout='constrained'); rows=[]
    for i,(name,v) in enumerate(workloads.items()):
        for q,w,c in zip(lengths,v,np.cumsum(v)):rows.append(dict(frames=q,architecture=name,per_update_pairs=w,cumulative_pairs=c))
        for a,value in zip(ax,(v,np.cumsum(v))): a.plot(lengths,value,label=name,color=COLORS[i],ls=('-', '--', ':','-.')[i])
    for a,lab in zip(ax,('Pairs per 16 arrived frames','Cumulative pairs')):
        a.set(xlabel='Input frames arrived',ylabel=lab,yscale='log')
    ax[1].legend(fontsize=8)
    atlas.table('P7_attention_count',rows)
    atlas.figure('P07','Attention interaction counts at a shared cadence','Native patch8 (196 spatial tokens), L16, tubelet2 for clip/global',
                 'Counts N² within each self-attention block, excludes S cross-attention, MLP, kernel choice, decoder, and transfers. '
                 'Frame-wise surrogate counts 16 separate frame attentions per tick, not original RVM. Neither FLOPs nor peak memory.',fig)
    p=atlas.out/'probe_timing.json'
    b0=sources/'temporal_final_20261010_results'/'result'/'B0'/'streaming'
    old=read_csv(b0/'clips.csv');proto=load_json(b0/'protocol.json')
    if 'VAL only' not in proto['sampling']: raise ValueError('Legacy streaming cohort is not VAL')
    legacy=[dict(case=opaque(r['patient']),received=int(r['clip'])*16,update_ms=float(r['stream_update_seconds'])*1000,
                 persistent_bytes=int(r['persistent_tensor_bytes'])) for r in old]
    atlas.table('P8_legacy_B0_GPU',legacy)
    fig,ax=plt.subplots(2,2,figsize=(10,7),layout='constrained')
    scope='Locked CPU timing pending.'
    if p.exists():
        t=load_json(p); r=t['rows']; atlas.table('P8_local_AR',r)
        memory=ax[0,1].twinx()
        cuda=t['device'].startswith('cuda')
        for i,rep in enumerate(sorted({q['rep'] for q in r})):
            v=[a for a in r if a['rep']==rep];x=[a['received'] for a in v]
            ax[0,0].plot(x,[a['update_ms'] for a in v],marker='.',lw=.8,alpha=.8,color=COLORS[i]);
            ax[0,1].plot(x,[a['persistent_bytes']/1024 for a in v],color=COLORS[0],alpha=.6)
            mkey='cuda_peak_bytes' if cuda else 'sampled_peak_rss_delta_bytes'
            memory.plot(x,[a[mkey]/1024**2 for a in v],color=COLORS[1],alpha=.35,ls='--')
        suffix='CUDA allocated peak' if cuda else 'Sampled RSS increment'
        scope=f'Local A-R EF21 {t["device"]} FP32, one real VAL cine, 3 replays, {t["threads"]} threads. '
        ax[0,0].set(ylabel='Clip update (ms)',title='A-R local, measured');ax[0,1].set(title='A-R engineering memory',ylabel='Persistent tensors (KiB)')
        memory.set_ylabel(suffix+' (MiB)',color=COLORS[1]);memory.spines['right'].set_visible(True)
    else:
        for a in ax[0]: a.set_axis_off()
    for i,key in enumerate(sorted({x['case'] for x in legacy})):
        v=[x for x in legacy if x['case']==key]
        ax[1,0].plot([a['received'] for a in v],[a['update_ms'] for a in v],color=COLORS[i],marker='.',lw=.75)
        ax[1,1].plot([a['received'] for a in v],[a['persistent_bytes']/1024 for a in v],color=COLORS[i],lw=.75)
    ax[1,0].set(title='Legacy B0 CUDA audit (separate model)',ylabel='Clip update (ms)');ax[1,1].set(title='Legacy B0 live tensors',ylabel='KiB')
    for a in ax.flat: a.set_xlabel('Arrived frames')
    atlas.figure('P08','Measured finite-stream engineering traces',f'{p}; {b0}',scope+'Decode, acquisition wait and head excluded from local time. RSS sampling is a process diagnostic, not exact tensor peak. Legacy B0 is separately plotted; neither a controlled A-R speedup nor a ranking of architectures.',fig)
    probe=atlas.out/'probe_operators.json'
    if probe.is_file():
        d=load_json(probe);atlas.table('P8_matched_operator_replay',d['rows'])
        fig,ax=plt.subplots(figsize=(7.5,4),layout='constrained')
        for j,k in enumerate(sorted({r['architecture'] for r in d['rows']})):
            groups={}
            for r in d['rows']:
                if r['architecture']==k: groups.setdefault(r['frames'],[]).append(r['update_ms'])
            xx=sorted(groups);ax.plot(xx,[np.median(groups[t]) for t in xx],marker=('o','s','^','D')[j],color=COLORS[j],label=k)
        ax.legend(fontsize=8);ax.set(xlabel='Frames arrived',ylabel='Update compute (ms, median of two repeats)',yscale='log')
        atlas.figure('P08b','Matched spatial-backbone operator timing',str(probe),d['scope']+f' Global input capped at {d["global_cap"]} locally. No accuracy comparison or extrapolated timing.',fig)


def conceptual(atlas):
    fig,ax=plt.subplots(figsize=(10,4.6),layout='constrained');ax.set(xlim=(0,10),ylim=(0,4.4));ax.axis('off')
    groups=(('Global prefix',3.6,'Joint attention over all available prefix tokens'),('Sliding window',2.6,'Joint window; old inputs expire'),
            ('Frame-recursive template',1.6,'Each new frame reads/writes bounded S'),('Clip-Recurrent L16',.6,'Joint local encoder; S and bounded recent descriptors across clips'))
    for i,(kind,y,label) in enumerate(groups):
        ax.text(.03,y,kind,va='center',fontsize=10)
        positions=np.linspace(3.3,7.8,4)
        for j,x in enumerate(positions):
            ax.text(x,y,'frame' if i==2 else 'clip',ha='center',va='center',color='white',bbox=dict(facecolor=COLORS[i],boxstyle='square,pad=.38',edgecolor='none'))
            if j and i>=2: ax.annotate('',(x-.30,y),(positions[j-1]+.30,y),arrowprops=dict(arrowstyle='->',color='#313a45'))
        if i<2:
            x0=positions[0 if i==0 else 1]-.4
            a=plt.Rectangle((x0,y-.31),positions[-1]+.4-x0,.62,ls='--',lw=1.5,fill=False,color=COLORS[i]);ax.add_patch(a)
        ax.text(4.95,y-.41,label,ha='center',fontsize=9)
    atlas.figure('P11','Temporal paths and visibility','Repository A-R mid-read implementation; other rows are conceptual templates',
                 'Global/sliding attention and recurrent state paths are structural, not observed accuracy or measured latency. Local clips can be internally bidirectional and must first arrive. The frame-wise template is not a claim about the historical RVM implementation.',fig)
    labels=['Within block joint encoding','Old context via bounded S','New full context per tick','Measured matched task + cost']
    rows=[('Global prefix',['All available','No','Growing prefix','Missing']),('Sliding window',['Window','No','Bounded window','Missing']),
          ('Frame-recursive template',['One frame','Yes','One frame','Missing']),('Clip-Recurrent',['L16','Yes','One clip','VAL only / no matched peers'])]
    fig,ax=plt.subplots(figsize=(11,3.1),layout='constrained');ax.axis('off')
    tab=ax.table(cellText=[r[1] for r in rows],rowLabels=[r[0] for r in rows],colLabels=labels,cellLoc='center',bbox=[.19,.14,.8,.75]);tab.auto_set_font_size(False);tab.set_fontsize(8);tab.scale(1,1.3)
    atlas.table('P12_capabilities',[dict(architecture=name,**dict(zip(labels,v))) for name,v in rows])
    atlas.figure('P12','Capability / evidence matrix','Structural contracts and this atlas',
                 'No matched task-performance/latency frontier: Global VideoMAE, sliding and frame-wise matched checkpoints or verified evaluations are absent. No fabricated Pareto trend.',fig)


def nifti_header(handle):
    import struct
    h=handle.read(352)
    if len(h)!=352 or h[344:348]!=b'n+1\0': raise ValueError('Expected single-file NIfTI-1')
    endian='<' if struct.unpack_from('<i',h)[0]==348 else '>'
    if struct.unpack_from(endian+'i',h)[0]!=348: raise ValueError('Invalid NIfTI header size')
    dim=struct.unpack_from(endian+'8h',h,40); dtype=struct.unpack_from(endian+'h',h,70)[0]
    offset=int(struct.unpack_from(endian+'f',h,108)[0]); zoom=struct.unpack_from(endian+'8f',h,76)
    return dict(shape=tuple(dim[1:dim[0]+1]),dtype=dtype,offset=offset,endian=endian,spacing=zoom[1:4],units=h[123])


def wall_audit(atlas,base,manifest):
    root=base/'SegRWMA'/'wallMotion'
    pool={p.name.split('-')[0]:p for p in root.glob('*-2D-A4C_image.nii.gz')}
    headers=[]
    for case,p in sorted(pool.items()):
        with gzip.open(p,'rb') as f: h=nifti_header(f)
        headers.append(dict(case=opaque(case),frames=h['shape'][2],width=h['shape'][0],height=h['shape'][1],
                            temporal_units=h['units']&56,frame_spacing=h['spacing'][2],
                            label_present=(root/p.name.replace('_image','_label')).is_file()))
    atlas.table('P4_SegRWMA_inventory',headers)
    extras=[dict(dataset='SegRWMA',local_image_count=len(headers),eligible64=sum(r['frames']>=64 for r in headers),
                 fps_available=sum(r['temporal_units']!=0 for r in headers),formal_labels_opened=bool(manifest),
                 gate='requires verified TRAIN/VAL phase manifest; never infer phase from wall area'),
            dict(dataset='CAMUS', local_image_count=len(list((base/'CAMUS'/'database_nifti').glob('*/*_4CH_half_sequence.nii.gz'))),
                 gate='local half sequences (ED-to-ES), auxiliary only'),
            dict(dataset='CardiacNet',local_image_count=len(list((base/'CardiacNet').rglob('*_image.nii.gz'))),
                 gate='no verified development split plus two-beat phase label map; not evaluated')]
    atlas.table('external_dataset_audit',extras)
    link='https://github.com/XiaoweiXu/Segment-level-Assessment-of-Regional-Wall-Motion-Abnormality-from-Echocardiography-Images'
    if not manifest:
        atlas.figure('P04b','SegRWMA wall geometry eligibility',link,
                     f'{len(headers)} 2D A4C image headers, {sum(r["frames"]>=128 for r in headers)} with >=128 frames, '
                     f'{sum(r["frames"]>=192 for r in headers)} with >=192. Author annotation design alone does not identify per-frame phase or local TRAIN/VAL membership. '
                     'No label payload opened and no phase pairing inferred. Provide --segrwma-development-csv with verified development IDs and phase indices.')
        return
    output=[]
    for d in read_csv(manifest):
        if d['split'].upper() not in ('TRAIN','VAL'): raise ValueError('SegRWMA phase input must contain development records only')
        case=d['case']; p=pool[case]; phases=['ed1','mid1','es1','ed2','mid2','es2']; ids=[int(d[k]) for k in phases]
        if not all(a<b for a,b in zip(ids,ids[1:])): continue
        with gzip.open(root/p.name.replace('_image','_label'),'rb') as f:
            h=nifti_header(f); w,y,n=h['shape'];
            if h['dtype']!=2 or max(ids)>=n or min(ids)<0: raise ValueError('Unexpected label format or frame index')
            f.seek(h['offset']); arr=np.frombuffer(f.read(w*y*n),dtype='u1').reshape(n,y,w)
        nonempty=np.flatnonzero(arr.any(axis=(1,2)))
        if set(ids)!=set(nonempty):
            output.append(dict(case=opaque(case),status='nonempty_frames_do_not_match_phase_metadata',nonempty_frames=len(nonempty)))
            continue
        for phase,i,j in zip(('ED','MID','ES'),ids[:3],ids[3:]):
            a,b=(arr[k]>0 for k in (i,j)); output.append(dict(case=opaque(case),phase=phase,status='ok',source_delta=j-i,
                            wall_pixels_1=int(a.sum()),wall_pixels_2=int(b.sum()),wall_iou=float((a&b).sum()/(a|b).sum())))
    atlas.table('P4_SegRWMA_wall_pairs',output)
    good=[r for r in output if r['status']=='ok']
    if not good:
        atlas.figure('P04b','SegRWMA wall geometry eligibility',link,'No verified six-phase matches; see audit CSV.');return
    fig,ax=plt.subplots(figsize=(6,3),layout='constrained');ax.boxplot([[r['wall_iou'] for r in good if r['phase']==p] for p in ('ED','MID','ES')]);ax.set(xticks=[1,2,3],xticklabels=['ED','MID','ES'],ylabel='Same-phase wall mask IoU')
    atlas.figure('P04b','SegRWMA: same-phase regional wall geometry',f'{link}; supplied development phase manifest',
                 f'{len({r["case"] for r in good})} development videos with six matched nonempty label frames. Wall geometry only, not cavity area, EF or volume.',fig)


def prior_aux(atlas,sources):
    prior=sources/'phenomenon_atlas_20261117'
    for code,f,title in [('P01','T2_T3.svg','Appearance versus reference geometry'),('P02','T4.svg','Temporal budgets on annotated half cycles')]:
        src=prior/'figures'/f
        if src.is_file():
            shutil.copy2(src,atlas.out/'figures'/f'{code}.svg')
            atlas.notes.append(dict(id=code,title=title,sources=str(src),note='Reuse existing development atlas. Half-cycle/endpoint evidence; no complete-cycle opposite-motion or multi-beat ground truth inferred.',drawn=True,extension='svg'))


def ted_aux(atlas):
    path=atlas.out/'probe_ted.json'
    if not path.is_file(): return
    d=load_json(path); accepted=d['series']; full=[r for r in accepted if r['full_cycle_usable']]
    atlas.table('P1_TED_match_audit',d['attempts'])
    atlas.table('P1_TED_native_trajectory',[dict(case=r['case'],split=r['split'],frame=i,time_s=i/r['fps'],
                  area_mm2=a,es=r['es'],full_cycle_usable=r['full_cycle_usable']) for r in accepted for i,a in enumerate(r['area_mm2'])])
    if not accepted:
        observed=[r['score'] for r in d['attempts'] if 'score' in r]
        detail=f' Best two-endpoint score {max(observed):.4f}, required 0.995.' if observed else ''
        atlas.figure('P01b','TED opposite-motion test',str(path),
                     'None of the first 25 passed strict development endpoint matching.'+detail+' No TED contours opened.');
        atlas.figure('P02b','TED full-cycle time-scale test',str(path),'Blocked by the same endpoint matching gate. The existing CAMUS half-cycle panel remains separate.');return
    e=d['example']; fig,ax=plt.subplots(1,3,figsize=(10.2,3.4),layout='constrained')
    if e:
        r=next(r for r in full if r['case']==e['case']);fps=r['fps'];t=np.arange(r['frames'])/fps
        ax[0].plot(t,r['area_mm2'],color=COLORS[0]);ax[0].set(xlabel='Seconds',ylabel='Reference cavity area (mm²)',title=r['case'][:8])
        for i,k in enumerate(('early','late')):
            s=e[k];ax[0].scatter(t[s],r['area_mm2'][s],color=COLORS[i+1],zorder=3)
            ax[i+1].imshow(e['frames'][i],cmap='gray',vmin=0,vmax=255);ax[i+1].contour(e['masks'][i],levels=[.5],colors=[COLORS[i+1]],linewidths=1.1)
            ax[i+1].set_title(f'{k.capitalize()} {t[s]:.2f}s\nSlope {e[k+"_rate"]:+.2f} amplitudes/s');ax[i+1].axis('off')
    else:
        for r in accepted:
            v=np.asarray(r['area_mm2']);ax[0].plot(np.arange(len(v))/r['fps'],v,alpha=.45)
        ax[0].set(xlabel='Seconds',ylabel='Reference cavity area (mm²)');ax[1].axis('off');ax[2].axis('off')
    atlas.figure('P01b','TED same-area, opposite local directions',str(path),
                 f'{len(accepted)}/25 strict two-endpoint development matches; {len(full)} meet the fixed area-recovery criterion; '
                 f'{sum(r["opposite"] is not None for r in full)} meet the predeclared 5% equal-area and signed-slope rule. '
                 'One fixed pseudonym-priority example if eligible. This tests area ambiguity, not perceptual image identity. A single reference cycle with interpolation/review between manual anchors.',fig)
    ranges=[]
    for r in accepted:
        area=np.asarray(r['area_mm2']); span=area.max()-area.min()
        if span<=0:continue
        for n in (2,4,8,16,24,32,48,64):
            if len(area)<n: continue
            chunks=np.lib.stride_tricks.sliding_window_view(area,n)
            ratio=np.ptp(chunks,axis=-1)/span
            ranges.append(dict(case=r['case'],frames=n,ms=1000*(n-1)/r['fps'],starts=len(ratio),avg_fraction=float(ratio.mean()),
                               max_fraction=float(ratio.max()),split=r['split'],full_cycle_usable=r['full_cycle_usable']))
    atlas.table('P2_TED_timescale',ranges)
    fig,ax=plt.subplots(1,2,figsize=(9,3.6),layout='constrained')
    ns=sorted({r['frames'] for r in ranges})
    for scope,col in ((ranges,COLORS[0]),([r for r in ranges if r['full_cycle_usable']],COLORS[1])):
        label='Matched' if col==COLORS[0] else 'Complete-recovery subset'
        q=[(n,[r['avg_fraction'] for r in scope if r['frames']==n]) for n in ns];q=[(n,v) for n,v in q if v]
        if not q: continue
        ax[0].plot([x[0] for x in q],[np.mean(v) for _,v in q],label=label,marker='o',color=col)
        ax[1].plot([x[0] for x in q],[len(v) for _,v in q],label=label,marker='o',color=col)
    ax[0].set(xlabel='Contiguous observed frames',ylabel='Mean fraction of case area range',ylim=(0,1));ax[0].legend(fontsize=8)
    ax[1].set(xlabel='Contiguous observed frames',ylabel='Eligible patients');ax[1].legend(fontsize=8)
    atlas.figure('P02b','TED area evidence versus temporal scale',str(path),
                 'Average within each case over all legal contiguous windows before equal-case aggregation. Real ms, starts and per-length eligibility in CSV. '
                 'Changing denominators are explicit. Range refers to the observed reference cycle, not EF or a multi-beat trajectory.',fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=Path('G:/SRTP/dataset/EchoNet-Dynamic'))
    p.add_argument('--sources',type=Path,default=ROOT/'outputs');p.add_argument('--output',type=Path,default=DEFAULT)
    p.add_argument('--periodicity-cases',type=int,default=128);p.add_argument('--reuse-periodicity',action='store_true')
    p.add_argument('--segrwma-development-csv',type=Path)
    a=p.parse_args(); atlas=Atlas(a.output); plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    metadata,counts=development(a.data)
    prior_aux(atlas,a.sources)
    ted_aux(atlas)
    if a.reuse_periodicity:
        old={x['id']:x for x in load_json(a.output/'figure_index.json')}
        atlas.notes.extend(old[k] for k in ('P03','P03b') if k in old)
    else:
        print('P3 cine scan',flush=True); population(atlas,a.data,metadata,counts,a.periodicity_cases)
    print('P4/P5 geometry and endpoints',flush=True);geometry(atlas,a.sources,metadata);wall_audit(atlas,a.data.parent,a.segrwma_development_csv); endpoint(atlas,a.sources,metadata,counts)
    print('P6/7/8/9/10/11/12',flush=True);ef_windows(atlas,a.sources,metadata);cost(atlas,a.sources);histories(atlas,a.sources);conceptual(atlas)
    atlas.finish();print(a.output,flush=True)


if __name__=='__main__': main()
