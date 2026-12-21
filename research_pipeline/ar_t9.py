"""JO with per-patient TRAIN-only EF weighting for complete traced pairs."""
from collections import defaultdict
import torch

from . import ar_jo as jo, ar_joint_stream as js


def inside(targets, end):
    return len(targets)==2 and targets[0]!=targets[1] and min(targets)>=end-64 and max(targets)<end


def weights(targets, nframes):
    if any(t<0 or t>=nframes for t in targets):
        raise ValueError('Trace outside real frames')
    return tuple(1+int(inside(targets,e)) for e in range(64,min(nframes,128)+1,16))


def weighted_mae(pred, target, w):
    if len(w)!=len(pred) or not w:
        raise ValueError('Missing or padded read')
    errors = (pred-target).abs()
    if min(w)==max(w):
        return errors.mean()
    return (errors.reshape(len(w),-1).mean(1)*errors.new_tensor(w)).sum()/sum(w)


class PairStream(jo.StartStream):
    audit = None

    def before_epoch(self,epoch,cfg,selection,beat):
        self.audit = super().before_epoch(epoch,cfg,selection,beat)
        self.seen = set()
        self.counts = defaultdict(int)
        return self.audit

    def record(self,s,w):
        if self.audit is None:
            return
        ix = int(s['sample_id'])
        if ix in self.seen:
            raise ValueError('Duplicate training patient')
        self.seen.add(ix)
        if w:
            c = self.counts
            hits = w.count(2)
            c['ef_cases'] += 1
            c['ef_reads'] += len(w)
            c['pair_reads'] += hits
            c['pair_cases'] += int(hits>0)
            c['changed_cases'] += int(0<hits<len(w))
            c['mass_before'] += hits/len(w)
            c['mass_after'] += 2*hits/sum(w)
        if len(self.seen)==len(self.train):
            c = dict(self.counts)
            if c.get('ef_reads',0)!=self.audit['ef_reports']:
                raise ValueError('Lost EF supervision')
            for k in ('mass_before','mass_after'):
                c[k]=c.get(k,0)/max(c.get('ef_cases',0),1)
            self.audit.update(c)

    def loss(self,samples):
        replay = self.recompute or sum(len(s['video']) for s in samples)>40*16
        pred,logits = js.forward(self.model,samples,recompute=replay)
        errors = []
        for s,y in zip(samples,pred,strict=True):
            w = ()
            if s['ef'] is not None:
                w = weights(s['targets'],s['nframes'])
                errors.append(weighted_mae(y,s['ef'],w))
            self.record(s,w)
        e = torch.stack(errors).mean() if errors else None
        seg = [s for s in samples if s['targets']]
        g = js.objective(logits,seg) if seg else None
        if self.denominators is not None:
            den, = {self.denominators[int(r['sample_id'])] for r in samples}
        else:
            den = len(samples),len(errors),len(seg)
        val = js.scaled(samples,(e,g),den)
        self.last_metrics = dict(ef_component=e.detach() if e is not None else val.new_zeros(()),
                                 seg_component=g.detach() if g is not None else val.new_zeros(()))
        return val


def build(cfg,stage,source,device):
    base = jo.build(cfg,stage,source,device)
    out = PairStream(base.model,base.train,base.val,base.task,base.metadata,True,False)
    out.native_config = base.native_config
    out.metadata['ef_train'] = 'TRAIN only: 2 if both distinct traces in latest 64 else 1; normalize within patient'
    return out


def verify_exposure(rows,reference):
    if len(rows)!=8 or len(reference)!=8:
        raise ValueError('Incomplete JO trajectory')
    fields = ('epoch','order_sha256','origin_sha256','window_sequence_sha256','traces','ef_reports',
              'visited_windows','observed_frames','successful_updates')
    for r,ref in zip(rows,reference,strict=True):
        if any(r[k]!=ref[k] for k in fields):
            raise ValueError('JO exposure changed')
        if (int(r['ef_cases'])!=7427 or int(r['ef_reads'])!=35451 or int(r['traces'])!=14920
                or not 0<int(r['changed_cases'])<=int(r['pair_cases'])<=7427
                or not 0<int(r['pair_reads'])<35451 or not 0<float(r['mass_before'])<float(r['mass_after'])<1):
            raise ValueError('Invalid weighting coverage')


def diagnostics(ef_rows,seg_rows):
    """Post hoc VAL only. Do not treat absence of a complete annotation pair as absence of a beat."""
    targets = defaultdict(list)
    for r in seg_rows:
        if r['model']=='JR':
            targets[r['case']].append(int(r['f']))
    if any(len(t)!=2 or t[0]==t[1] for t in targets.values()):
        raise ValueError('Unexpected annotations')
    groups = defaultdict(lambda:defaultdict(list))
    for r in ef_rows:
        key = r['case']
        t = targets.get(key,())
        e = int(r['end'])
        complete = inside(t,e)
        first = complete and (e==64 or not inside(t,e-16))
        values = [abs(float(r[k])-float(r['target'])) for k in ('JR','T9')]
        for name in ('covered' if complete else 'not_covered','first_covered' if first else 'other'):
            groups[name][key].append(values)
    out = {}
    for name,cases in groups.items():
        scores = [sum(sum(v[j] for v in vs)/len(vs) for vs in cases.values())/len(cases) for j in range(2)]
        out[name] = dict(cases=len(cases),reads=sum(map(len,cases.values())),JR=scores[0],T9=scores[1],
                         delta_pp=scores[1]-scores[0])
    return out
