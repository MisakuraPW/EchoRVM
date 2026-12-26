"""A01: identical evidence, two segmentations, one held-out future target."""
import torch
from .ar_rellag import RelLag,local_view
from .mae_execution import active_clip_loss

PATHS = ((8,6,10,8),(8,10,6,8))


def indices(order,width,count=8):
    sites = order[:,:width].sort(1).values
    return (sites[:,None]+196*torch.arange(count,device=order.device)[None,:,None]).flatten(1)


def segment(m,x,state,order,padding=0.):
    n = x.size(1)
    if not 0<n<=16 or n%2:
        raise ValueError('Only complete tubelets')
    if n<16:
        x = torch.cat([x,x.new_full((len(x),16-n,*x.shape[2:]),padding)],1)
    # Non-overlapping patch embedding. Padded sites never reach block one.
    ids = indices(order,19,n//2)
    return m.encode_current(x,None,state,visible_indices=ids)


def predict(m,prefix,q,order,path,padding=0.):
    state = None
    for clip in prefix.split(path,dim=1):
        encoded,raw = segment(m,clip,state,order,padding)
        write = raw if m.memory_write_source=='local' else encoded
        _,state = m._call(m.memory,write.mean(1,keepdim=True),state)
    encoded,_ = segment(m,q,state,order)
    # Q access only. Its history has reached it through the normal L6 reader.
    return m.lag_predictor(encoded.reshape(len(q),8,19,-1).mean((1,2))).float()


@torch.no_grad()
def target(teacher,q,y,order):
    wide = indices(order,38)
    tic = local_view(teacher,q,wide,unit=False)[:,4:]
    toc = local_view(teacher,y,wide,unit=False)[:,:4]
    return (toc-tic).mean((1,2))


def components(m,teacher,samples,seed,epoch,*,panel=False):
    pixel = active_clip_loss(m,samples,seed)
    chosen = [r for r in samples if len(r['video'])==64 and
              (panel or (int(r['record_index'])+epoch)%4==0)]
    if not chosen:
        return pixel,None
    device = next(m.parameters()).device
    if next(teacher.parameters()).device!=device:
        teacher.to(device)
    order = torch.cat([torch.rand(1,196,device=device,generator=torch.Generator(device=device)
                      .manual_seed(seed+int(r['record_index'])*1009)).argsort(-1) for r in chosen])
    x = torch.stack([r['video'].to(device) for r in chosen])
    if x.size(2)==1:
        x = x.expand(-1,-1,m.in_chans,-1,-1)
    p,q,y = x.split([32,16,16],dim=1)
    a,b = [predict(m,p,q,order,path) for path in PATHS]
    return pixel,(a,b,target(teacher,q,y,order))


def errors(result,rms,mean):
    a,b,y = result
    truth = y/rms
    fixed = y.new_tensor(mean)/rms
    prediction = .5*((a-truth).square()+(b-truth).square()).mean()
    agreement = (a-b).square().mean()
    return prediction+.25*agreement,dict(future=prediction.detach(),consistency=agreement.detach(),
        constant=(truth-fixed).square().mean(),variance=((a+b)/2).detach().var(0,unbiased=False).mean())


class Future(RelLag):
    def loss(self,samples):
        epoch = int(self.train.dataset.epoch.value)
        pixel,result = components(self.model,self.teacher,samples,self.seed+epoch*1000003,epoch)
        zero = pixel.new_zeros(())
        stats = dict.fromkeys(('future','consistency','constant','variance'),zero)
        aux = zero
        if result is not None:
            aux,stats = errors(result,self.calibration['rms'],self.calibration['target_mean'])
        n = len(result[0]) if result is not None else 0
        # Patient weighted, including short/pixel-only rows; expected quarter normalized.
        factor = 4*n/len(samples)
        self.last_metrics = dict(pixel=pixel.detach(),fraction=pixel.new_tensor(n/len(samples)),
                                 **{k:v*factor for k,v in stats.items()})
        return pixel+self.calibration['weight']*factor*aux
