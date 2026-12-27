"""Current writer state queries four positive content partitions, including retired tokens."""
import torch
from torch import nn
from torch.nn import functional as F
from .ar_jc import Summary, merge

VERSION = 'RQuery.four_mass.v1'


class Query(nn.Module):
    def __init__(self):
        super().__init__()
        self.key = nn.Linear(64,4,bias=False)
        self.query = nn.Linear(384,4,bias=False)
        nn.init.zeros_(self.query.weight)

    def scores(self,head,z,pos):
        x = head.norm(z+pos)
        log_key = self.key(F.layer_norm(z,(64,))).log_softmax(-1)
        return x,head.score(x)+log_key

    def log_query(self,state):
        return self.query(F.layer_norm(state.reshape(len(state),384).float(),(384,))).log_softmax(-1)

    def read(self,head,z,pos,state,history):
        x,a = self.scores(head,z,pos)
        def group(n):
            logits = a[:,:n].transpose(1,2)
            return Summary(logits.softmax(-1) @ x[:,:n],logits.logsumexp(-1,keepdim=True))
        total = merge(history,group(64))
        weights = (total.mass.squeeze(-1)+self.log_query(state)).softmax(-1)
        h = (total.mean*weights.unsqueeze(-1)).sum(1)
        return head.regress(h).squeeze(-1)*100,merge(history,group(16))


def install(head):
    with torch.random.fork_rng(devices=[]):
        head.rquery = Query()


@torch.no_grad()
def diagnostic(net,video):
    """Condition the same retired bank on consecutive true states, TRAIN only."""
    from .ar_jm import Live
    reader = Live(net)
    head = net.ef
    retired,tv = [],[]
    for clip in video.split(16,1):
        prev = reader.state
        oldest = reader.reader.d[0] if len(reader.reader.d)==3 else None
        reader.push(clip)
        if retired:
            a = torch.cat(retired,1)
            def weights(s):
                return (a+head.rquery.log_query(s)[:,None]).logsumexp(-1).softmax(1)
            tv.append(float((weights(prev)-weights(reader.state)).abs().sum()/2))
        if oldest is not None:
            _,score = head.rquery.scores(head,oldest.repeat_interleave(2,1),reader.reader.pos[:,:16])
            retired.append(score)
    return dict(retired_tv=tv,mean_tv=sum(tv)/len(tv))
