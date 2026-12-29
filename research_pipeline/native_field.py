"""Resample a single TRAIN-fixed physical field from the source cine, not the cache."""
import gzip
import struct

import cv2
import numpy as np
import torch
import torch.nn.functional as F


def projected_fit(fit):
    i,j,h,w = fit
    return tuple(a*224/144 for a in (i-36,j-44,h,w))


def sample(image,fit,label=False):
    i,j,h,w = projected_fit(fit)
    dy,dx = image.shape[0]/h,image.shape[1]/w
    # Output centre to input centre, including the half-pixel convention.
    affine = np.array([[dx,0,(.5-j)*dx-.5],[0,dy,(.5-i)*dy-.5]])
    if not label:
        image = cv2.GaussianBlur(image,(5,5),.4*dx,sigmaY=.4*dy)
    mode = cv2.INTER_NEAREST if label else cv2.INTER_LINEAR
    return cv2.warpAffine(image,affine,(224,224),flags=mode|cv2.WARP_INVERSE_MAP)


def read(path,record,fit,cache,times):
    n,h,w = record['thw']
    with gzip.open(path,'rb') as stream:
        header = stream.read(352)
        _,width,height,count,channels = struct.unpack_from('<5h',header,40)
        assert (width,height,count)==(w,h,n) and record['step_y']==1
        assert struct.unpack_from('<hh',header,70)==(2,8)
        assert struct.unpack_from('<f',header,108)[0]==352
        source = np.frombuffer(stream.read(),np.uint8).reshape(channels,n,h,w)
    i,j,a,b = fit
    values = {}
    for t in times:
        if record['role']=='cine_three_plane_mean':
            frame = ((source[:,t].sum(0,dtype=np.uint16)+1)//3).astype(np.uint8)
        else:
            assert record['role'] in ('cine','cine_plane0')
            frame = source[0,t]
        full = cv2.resize(frame.astype(np.float32),(b,a),interpolation=cv2.INTER_AREA)
        assert np.array_equal(cache[t,i:i+a,j:j+b],(full/255).astype(np.float16))
        values[t] = (sample(frame,fit)/255.).astype(np.float16)
    if len(times)==n:
        return np.stack([values[t] for t in range(n)])
    return values


def restore(z,fit=None,shape=(224,224)):
    if fit is None:
        out = z.new_zeros(len(z),z.shape[1],224,224)
        out[:,1:] = -1e4
        out[:,:,36:180,44:188] = F.interpolate(z,(144,144),mode='bilinear',align_corners=False)
        return out
    i,j,h,w = projected_fit(fit)
    y = (torch.arange(shape[0],device=z.device)+.5)*h/shape[0]+i
    x = (torch.arange(shape[1],device=z.device)+.5)*w/shape[1]+j
    v,u = torch.meshgrid(y/112-1,x/112-1,indexing='ij')
    grid = torch.stack([u,v],-1).expand(len(z),-1,-1,-1)
    out = F.grid_sample(z,grid,padding_mode='border',align_corners=False)
    out[:,1:].masked_fill_((grid.abs()>1).any(-1)[:,None],-1e4)
    return out


def jitter(gray,z,mask,scale,dx,dy):
    theta = z.new_tensor([[scale,0,dx],[0,scale,dy]])[None].expand(len(z),-1,-1)
    def transform(x,mode):
        grid = F.affine_grid(theta,x.size(),align_corners=False)
        return F.grid_sample(x,grid,mode=mode,align_corners=False)
    y = transform(mask[:,None].float(),'nearest')[:,0].to(mask.dtype)
    if not y.flatten(1).any(1).all():
        return gray,z,mask
    if gray.ndim==4:
        missing = gray[:,:,:1,:1]<0
        image = transform(gray,'bilinear').masked_fill(missing,-1)
    else:
        image = transform(gray[:,None],'bilinear')[:,0]
    return image,transform(z,'bilinear'),y
