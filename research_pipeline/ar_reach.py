"""TRAIN-only origin choice. No endpoint information enters inference."""
from collections import Counter
from .ar_t6 import Shifted
from . import ar_jo as jo


def interval(n,targets,ef):
    if not ef or len(set(targets))!=2 or len(targets)!=2:
        return None
    u,v = sorted(targets)
    keep = min(128,n//16*16)
    hi = min(u,n-keep)
    for end in range(64,keep+1,16):
        lo = max(0,v+1-end)
        if hi-lo+1>=8:
            return lo,hi
    return None


def first(n,targets,ef,start):
    # 0 = no distinct pair seen by a mature read in this TRAIN trajectory.
    if not ef or len(set(targets))!=2:
        return 0
    return next((t for t in range(64,min(n,128)+1,16) if max(targets)<start+t),0)


class Reach(Shifted):
    def start(self,i,epoch):
        old = super().start(i,epoch)
        # A feasible interval always has hi >= 7, hence a zero JO origin
        # can only mean a natural epoch or an ineligible patient.
        if not old:
            return 0
        key,targets,_,_ = self.records[i]
        bounds = interval(self.cases[i]['frames'],targets,self.labels[i] is not None)
        if bounds is None:
            return old
        lo,hi = bounds
        return int(jo._rng(42,'reach-origin',key,epoch).integers(lo,hi+1))

    def audit(self,epoch):
        info = super().audit(epoch)
        hist,paired = Counter(),Counter()
        reads = changed = natural = eligible = 0
        for i,(_,targets,_,_) in enumerate(self.records):
            n,ef = self.cases[i]['frames'],self.labels[i] is not None
            old,s = super().start(i,epoch),self.start(i,epoch)
            if (not old and s) or s>min(targets,default=n) or jo.count(n-s,ef)!=jo.count(n,ef):
                raise ValueError('Reach changed a natural origin or lost real supervision')
            natural += old==0
            changed += old!=s
            eligible += bool(old and interval(n,targets,ef))
            hist[s] += 1
            reads += jo.count(n,ef)
            paired[first(n,targets,ef,old),first(n,targets,ef,s)] += 1
        if reads!=info['ef_reports'] or sum(hist.values())!=len(self):
            raise ValueError('Incomplete Reach audit')
        bins = (0,64,80,96,112,128)
        info.update(origin_hist=','.join(str(hist[i]) for i in range(max(15,max(hist))+1)),
                    jo_zero=natural,reach_changed=changed,reach_eligible=eligible,
                    reach_gt15=sum(v for k,v in hist.items() if k>15),
                    jo_to_reach_first=','.join(str(paired[a,b]) for a in bins for b in bins))
        return info
