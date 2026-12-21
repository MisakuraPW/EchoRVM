"""Static field-of-view prior inferred once from unlabeled TRAIN images."""
import numpy as np
import torch

from .artifacts import digest


def tile(x):
    if x.ndim==4:
        x = x[...,0]
    if x.shape[1:]!=(112,112) or x.dtype!=np.uint8 or not len(x):
        raise ValueError('Expected nonempty native uint8 ultrasound')
    return x.reshape(len(x),14,8,14,8).transpose(0,1,3,2,4).reshape(len(x),196,64)


def template(records):
    train = sorted((c for c in records if c['split'].strip().lower()=='train'), key=lambda c:c['patient'])
    if len(train)!=len({c['patient'] for c in train}):
        raise ValueError('Expected distinct TRAIN videos')
    rng = np.random.default_rng(4021)
    ids = rng.choice(len(train),704,replace=False)

    def read(i):
        return np.load(train[i]['path'], mmap_mode='r', allow_pickle=False)

    occ = []
    for i in ids[:512]:
        x = read(i)
        z = tile(x[np.linspace(0,len(x)-1,8,dtype=int)])
        occ.append(z.max((0,2))>=5)
    counts = np.sum(occ,axis=0)
    blank = counts/512<=.05
    if not (blank.any() and (~blank).sum()>=19):
        raise ValueError('No usable fixed FOV')
    protocol = dict(seed=4021, train=len(train), fit=512, threshold=5, rate=.05,
                    fit_sha=digest([train[i]['patient'] for i in ids[:512]]),
                    blank=np.flatnonzero(blank).tolist())
    protocol['sha256'] = digest(protocol)

    windows, segments = [], []
    for i in ids[512:]:
        x = read(i)
        n = min(len(x),64)
        j = rng.integers(0,len(x)-n+1)
        z = tile(x[j:j+n])
        windows.append(z.max((0,2))==0)
        segments.extend(z[t:t+16].max((0,2))==0 for t in range(0,n,16))

    def diagnostic(rows):
        a = np.stack(rows)
        return dict(n=len(a), E0=float(19*a.mean()), EFOV=float(19*a[:,~blank].mean()),
                    blank_fraction_in_excluded=float(a[:,blank].mean()),
                    zero_frequency=a.mean(0).tolist())

    return protocol, dict(scope='192 disjoint TRAIN cases. Includes last partial diagnostic clips only; '
                                'no held-out split or current-window template adaptation.',
                         audit_sha=digest([train[i]['patient'] for i in ids[512:]]),
                         occupied=counts.tolist(), windows=diagnostic(windows), segments=diagnostic(segments))


def attach(model, protocol):
    if protocol['sha256']!=digest({k:v for k,v in protocol.items() if k!='sha256'}):
        raise ValueError('Changed FOV protocol')
    bad = protocol['blank']
    if (model.anchor_tube or model.trend_slot or model.asymmetric_mask or model.research_mask!='tube'
            or tuple(model.token_grid)!=(8,14,14) or model.visible_spatial_tokens(0)!=19
            or len(bad)!=40 or bad!=sorted(set(bad)) or min(bad)<0 or max(bad)>=196):
        raise ValueError('Wrong geometry, mask combination or static blank count')
    blank = torch.zeros(196,dtype=torch.bool,device=next(model.parameters()).device)
    blank[bad] = True
    model.register_buffer('efov_blank', blank, persistent=False)
