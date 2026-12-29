"""Server-local split and image adapters; no patient identifiers in summary files."""
import collections
import csv
import hashlib
import json
from pathlib import Path
import random
import zipfile

import cv2
import numpy as np

ROOT = Path('/root/autodl-tmp/datasets')
FS = Path('/root/autodl-fs/datasets')
CACHE = ROOT/'_cpu_cache_v1'
PRIVATE = ROOT/'private/_cpu_cache_v1/GEMS_LV'
SPLITS = ('train','val','test')
SETS = ('CAMUS','TED','CardiacNet','GEMS_LV','EchoNSTE-MI')


def lines(path):
    with path.open(encoding='utf-8') as f:
        yield from map(json.loads,f)


def split_keys(keys):
    groups = sorted(set(keys))
    random.Random(42).shuffle(groups)
    return {g:SPLITS[int(i>=int(.8*len(groups)))+int(i>=int(.9*len(groups)))]
            for i,g in enumerate(groups)}


def cohorts(name,*,images_only=False):
    rows = []
    if name=='CAMUS':
        root = FS/name
        for split,suffix in zip(SPLITS,['training','validation','testing']):
            for case in (root/'database_split'/('subgroup_'+suffix+'.txt')).read_text().split():
                for view in ('2CH','4CH'):
                    prefix = root/'database_nifti'/case/(case+'_'+view)
                    rows.append(dict(group=case,key=prefix.name,view=view,split=split,
                                     path=Path(str(prefix)+'_half_sequence.nii.gz')))
    elif name=='EchoNSTE-MI':
        with (FS/name/'v1/files.csv').open(encoding='utf-8-sig') as f:
            data = list(csv.DictReader(f))
        # Bind even ambiguous cross-class numeric IDs and exact duplicates.
        # This is stricter than scoring, which never joins different diagnoses.
        parent = {int(r['id_in_filename']):int(r['id_in_filename']) for r in data}
        def find(i):
            while parent[i]!=i:
                i = parent[i]
            return i
        seen = {}
        for r in data:
            i = int(r['id_in_filename'])
            parent[find(i)] = find(seen.setdefault(r['sha256'],i))
        for r in data:
            case = r['class_id_filename_group']
            rows.append(dict(group=str(find(int(r['id_in_filename']))),case=case,
                             key=case+'_'+r['view'],path=ROOT/name/'v1'/r['relative_path']))
    elif name=='CardiacNet':
        root = CACHE/name
        records = {r['key']:r for r in lines(root/'index_ready.jsonl')}
        links = {} if images_only else {r['split_group']:r for r in lines(root/'grouping/task_links.jsonl')}
        for g in lines(root/'grouping/content.jsonl'):
            if g['frames']<2 or g['hold_for_review']:
                continue
            r = records[g['representative']]
            link = None if images_only else links[g['split_group']]
            assert images_only or not link['conflict_tasks']
            rows.append(dict(group=g['split_group'],key=r['key'],fit=r['outputs']['112']['fit_yxhw'],
                             path=root/r['outputs']['112']['rel'],links=link,records=records))
    else:
        root = PRIVATE if name=='GEMS_LV' else CACHE/name
        groups = {r['group']:r['split_group'] for r in lines(root/'groups.jsonl')} if name=='GEMS_LV' else {}
        for r in lines(root/'index.jsonl'):
            rows.append(dict(group=groups[r['group']] if groups else r['key'],key=r['key'],
                             fit=r['outputs']['112']['fit_yxhw'],path=root/r['outputs']['112']['rel']))
    mapping = split_keys(r['group'] for r in rows)
    out = {s:[] for s in SPLITS}
    assigned = {}
    for r in rows:
        assert r['path'].is_file()
        split = r.get('split',mapping[r['group']])
        assert assigned.setdefault(r['group'],split)==split
        out[split].append(r)
    assert all(out.values()) and len(set(r['key'] for r in rows))==len(rows)
    return out


def summary(groups):
    return {s:dict(videos=len(rr),groups=len(set(r['group'] for r in rr)),
                   cases=len(set(r.get('case',r['group']) for r in rr)),
                   split_sha=hashlib.sha256(json.dumps(sorted(r['key'] for r in rr)).encode()).hexdigest())
            for s,rr in groups.items()}


def fit_shape(a):
    h,w = a.shape[-2:]
    ratio = 112/max(h,w)
    h,w = round(h*ratio),round(w*ratio)
    return (112-h)//2,(112-w)//2,h,w


def resize(a,fit,label=False):
    y,x,h,w = fit
    b = np.zeros((112,112),dtype=np.uint8)
    b[y:y+h,x:x+w] = cv2.resize(a.astype(np.uint8),(w,h),
        interpolation=cv2.INTER_NEAREST_EXACT if label else cv2.INTER_AREA)
    return b


def medical(path):
    import SimpleITK as sitk
    return sitk.GetArrayFromImage(sitk.ReadImage(str(path)))


def video(r):
    p = r['path']
    if p.suffix=='.npy':
        return np.load(p,mmap_mode='r',allow_pickle=False)
    if p.suffix=='.mp4':
        cap = cv2.VideoCapture(str(p))
        frames = []
        try:
            while True:
                ok,a = cap.read()
                if not ok:
                    break
                frames.append(resize(cv2.cvtColor(a,cv2.COLOR_BGR2GRAY),fit_shape(a[:,:,0])))
        finally:
            cap.release()
        return np.stack(frames)
    a = medical(p)
    r['fit'] = fit_shape(a)
    return np.stack([resize(f,r['fit']) for f in a])


def labels(name,rows):
    """Called only for one permitted split. TEST is opened by the locked evaluator."""
    by = {r['key']:r for r in rows}
    for r in rows:
        r.update(masks={},cls={},ef=[])
    if name=='GEMS_LV':
        d = PRIVATE/'targets'
        masks = np.load(d/'masks112.npy',mmap_mode='r')
        ef = np.load(d/'ef_pct.npy',mmap_mode='r')
        for t in lines(d/'endpoints.jsonl'):
            if t['cine'] in by and t['mask_ok']:
                i = t['frame0']
                y = (masks[t['target_row0']]>0).astype('uint8')
                prior = by[t['cine']]['masks'].setdefault(i,y)
                if not np.array_equal(prior,y):
                    raise ValueError('Inconsistent repeated GEMS endpoint')
        for t in lines(d/'cycles.jsonl'):
            keys = [v['cine'] for v in t['views'].values()]
            if not set(keys)&by.keys():
                continue
            assert all(k in by for k in keys)
            y = float(ef[t['source_row0']])
            if np.isfinite(y) and t['has_consistent_ef']:
                for k in keys:
                    by[k]['ef'].append((t['key'],y))
    elif name=='CardiacNet':
        targets = {r['key']:r for r in lines(CACHE/name/'native_targets/index.jsonl')}
        for r in rows:
            for task,keys in r['links']['task_members'].items():
                values = {int(Path(r['records'][k]['source']).parent.name==task) for k in keys}
                assert len(values)==1
                r['cls'][task] = values.pop()
                for k in keys:
                    if r['records'][k]['annotation_status']!='byte_verified':
                        continue
                    target = targets[k]
                    n,h,w = target['thw']
                    with zipfile.ZipFile(ROOT/target['path']) as z:
                        for i in range(n):
                            a = np.frombuffer(z.read(f'{i:06d}.bin'),np.int8).reshape(h,w)
                            if a.any():
                                assert 0<=a.min() and a.max()<=4
                                r['masks'][i,task] = resize(a,r['fit'],True)
                    break
    elif name=='EchoNSTE-MI':
        for r in rows:
            c = r['path'].parent.name
            assert c in ('NSTEMI','UAP')
            r['cls']['NSTEMI'] = int(c=='NSTEMI')
    else:
        ted = {x['key']:x for x in lines(CACHE/'TED/native_targets/index.jsonl')} if name=='TED' else {}
        for r in rows:
            if ted:
                t = ted[r['key']]
                cfg = ROOT/name/t['source'].replace('sequence_gt.mhd','info.cfg')
                frames = np.memmap(ROOT/t['path'],np.uint8,mode='r',shape=tuple(t['thw']))
                for i,a in enumerate(frames):
                    if a.any():
                        r['masks'][i] = resize(a[::2],r['fit'],True)
            else:
                cfg = r['path'].parent/('Info_'+r['view']+'.cfg')
            info = dict(line.strip().split(':',1) for line in cfg.read_text().splitlines() if ':' in line)
            r['ef'].append((r['group'],float(info['EF'])))
            if not ted:
                for phase in ('ED','ES'):
                    gt = r['path'].parent/(r['key']+'_'+phase+'_gt.nii.gz')
                    r['masks'][int(info[phase])-1] = resize(medical(gt).squeeze(),r['fit'],True)
    return rows


if __name__=='__main__':
    for name in SETS:
        print(name,[(s,x['videos'],x['groups'],x['cases']) for s,x in summary(cohorts(name)).items()])
