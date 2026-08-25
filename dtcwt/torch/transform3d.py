import numpy as np
import torch
from torch import nn

from dtcwt.coeffs import biort as load_biort, qshift as load_qshift
from dtcwt.defaults import DEFAULT_BIORT, DEFAULT_QSHIFT
from .common import Pyramid
from .lowlevel import coldfilt, colfilter, colifilt, filter_axis


HIGH_KEYS = ((0,1,0), (1,0,0), (1,1,0), (0,0,1), (0,1,1), (1,0,1), (1,1,1))


def _as_bcdhw(x):
    if not torch.is_tensor(x): x = torch.as_tensor(x)
    if not (x.dtype.is_floating_point and not x.dtype.is_complex): x = x.to(torch.get_default_dtype())
    ndim = x.ndim
    if ndim == 3: x = x[None, None]
    elif ndim == 4: x = x[None]
    elif ndim != 5: raise ValueError("Input must have shape [D,H,W], [C,D,H,W], or [B,C,D,H,W]")
    return x, ndim


def _restore(x, ndim):
    return x[0,0] if ndim == 3 else x[0] if ndim == 4 else x


def cube2c(y):
    a,b,c,d = y[...,0::2,0::2,0::2], y[...,0::2,1::2,0::2], y[...,1::2,0::2,0::2], y[...,1::2,1::2,0::2]
    e,f,g,h = y[...,0::2,0::2,1::2], y[...,0::2,1::2,1::2], y[...,1::2,0::2,1::2], y[...,1::2,1::2,1::2]
    p=torch.complex((a-g-d-f)*0.5,(b-h+c+e)*0.5)
    q=torch.complex((a-g+d+f)*0.5,(-b+h+c+e)*0.5)
    r=torch.complex((a+g+d-f)*0.5,(b+h-c+e)*0.5)
    s=torch.complex((a+g-d+f)*0.5,(-b-h-c+e)*0.5)
    return torch.stack((p,q,r,s), dim=2)


def c2cube(z):
    p,q,r,s = z[:,:,0],z[:,:,1],z[:,:,2],z[:,:,3]
    out=z.real.new_empty(z.shape[0],z.shape[1],z.shape[-3]*2,z.shape[-2]*2,z.shape[-1]*2)
    pr,pi,qr,qi,rr,ri,sr,si=p.real,p.imag,q.real,q.imag,r.real,r.imag,s.real,s.imag
    out[...,0::2,0::2,0::2]=(pr+qr+rr+sr)*0.5; out[...,1::2,0::2,1::2]=(-pr-qr+rr+sr)*0.5
    out[...,1::2,1::2,0::2]=(-pr+qr+rr-sr)*0.5; out[...,0::2,1::2,1::2]=(-pr+qr-rr+sr)*0.5
    out[...,0::2,1::2,0::2]=(pi-qi+ri-si)*0.5; out[...,1::2,1::2,1::2]=(-pi+qi+ri-si)*0.5
    out[...,1::2,0::2,0::2]=(pi+qi-ri-si)*0.5; out[...,0::2,0::2,1::2]=(pi+qi+ri+si)*0.5
    return out


class Transform3d(nn.Module):
    """Batched, differentiable 3-D DT-CWT with 28 directional subbands."""
    def __init__(self, biort=DEFAULT_BIORT, qshift=DEFAULT_QSHIFT, ext_mode=4):
        super().__init__(); self.ext_mode=ext_mode
        b=load_biort(biort) if isinstance(biort,str) else biort; q=load_qshift(qshift) if isinstance(qshift,str) else qshift
        if len(b)!=4 or len(q)!=8: raise NotImplementedError("Torch backend currently supports standard 4/8-filter wavelets")
        names=("h0o","g0o","h1o","g1o","h0a","h0b","g0a","g0b","h1a","h1b","g1a","g1b"); arrays=dict(zip(names,b+q))
        for name,value in arrays.items(): self.register_buffer(name,torch.as_tensor(np.asarray(value).reshape(-1),dtype=torch.float64))
        self._positive={name:bool(np.sum(np.asarray(arrays[name+"b"])*np.asarray(arrays[name+"a"]))>0) for name in ("h0","h1","g0","g1")}
    def _f(self,name,x): return getattr(self,name).to(device=x.device,dtype=x.dtype)
    def _analysis_level1_even(self,x):
        d,h,w=x.shape[-3:]; hd,hh,hw=d+1,h+1,w+1
        work=x.new_zeros(*x.shape[:-3],2*hd,2*hh,2*hw)
        work[...,:d,:h,:w]=x
        work[...,d,:h,:w]=x[...,-1,:,:]; work[...,:d,h,:w]=x[...,:,-1,:]
        work[...,:d,:h,w]=x[...,:,:,-1]; work[...,d,h,w]=x[...,-1,-1,-1]
        source=work[...,:hd,:hh,:w]
        high_w=filter_axis(source,-1,colfilter,self._f("h1o",x)); low_w=filter_axis(source,-1,colfilter,self._f("h0o",x))
        work[...,:hd,:hh,hw:]=high_w; work[...,:hd,:hh,:hw]=low_w
        source=work[...,:d,:h,:]
        low_h=filter_axis(source,-2,colfilter,self._f("h0o",x)); high_h=filter_axis(source,-2,colfilter,self._f("h1o",x))
        merged_h=torch.cat((low_h,high_h),-2)
        work=torch.cat((filter_axis(merged_h,-3,colfilter,self._f("h0o",x)),filter_axis(merged_h,-3,colfilter,self._f("h1o",x))),-3)
        regions=(work[...,:d,hh:hh+h,:w],work[...,hd:hd+d,:h,:w],work[...,hd:hd+d,hh:hh+h,:w],work[...,:d,:h,hw:hw+w],work[...,:d,hh:hh+h,hw:hw+w],work[...,hd:hd+d,:h,hw:hw+w],work[...,hd:hd+d,hh:hh+h,hw:hw+w])
        return work[...,:hd,:hh,:hw],torch.cat(tuple(cube2c(value) for value in regions),dim=2)

    def _synthesis_level1_even(self,low,high):
        hd,hh,hw=low.shape[-3:]; d,h,w=hd-1,hh-1,hw-1
        work=low.new_zeros(*low.shape[:-3],2*hd,2*hh,2*hw); work[...,:hd,:hh,:hw]=low
        regions=(
            (...,slice(0,d),slice(hh,hh+h),slice(0,w)),(...,slice(hd,hd+d),slice(0,h),slice(0,w)),
            (...,slice(hd,hd+d),slice(hh,hh+h),slice(0,w)),(...,slice(0,d),slice(0,h),slice(hw,hw+w)),
            (...,slice(0,d),slice(hh,hh+h),slice(hw,hw+w)),(...,slice(hd,hd+d),slice(0,h),slice(hw,hw+w)),
            (...,slice(hd,hd+d),slice(hh,hh+h),slice(hw,hw+w)))
        for idx,region in enumerate(regions): work[region]=c2cube(high[:,:,idx*4:(idx+1)*4])
        low_h=work[...,:,:h,:]; high_h=work[...,hh:hh+h,:]
        merged_h=filter_axis(low_h,-2,colfilter,self._f("g0o",low))+filter_axis(high_h,-2,colfilter,self._f("g1o",low))
        low_d=merged_h[...,:d,:,:]; high_d=merged_h[...,hd:hd+d,:,:]
        merged_d=filter_axis(low_d,-3,colfilter,self._f("g0o",low))+filter_axis(high_d,-3,colfilter,self._f("g1o",low))
        low_w=merged_d[...,:,:,:w]; high_w=merged_d[...,hw:hw+w]
        merged_w=filter_axis(low_w,-1,colfilter,self._f("g0o",low))+filter_axis(high_w,-1,colfilter,self._f("g1o",low))
        return merged_w[...,1:,1:,1:]
    def _analysis(self,x,level):
        nodes={(0,0,0):x}
        for pos,axis in enumerate((-3,-2,-1)):
            updated={}
            for key,value in nodes.items():
                if level==0:
                    low=filter_axis(value,axis,colfilter,self._f("h0o",x)); high=filter_axis(value,axis,colfilter,self._f("h1o",x))
                else:
                    low=filter_axis(value,axis,coldfilt,self._f("h0b",x),self._f("h0a",x),positive=self._positive["h0"]); high=filter_axis(value,axis,coldfilt,self._f("h1b",x),self._f("h1a",x),positive=self._positive["h1"])
                k=list(key); k[pos]=0; updated[tuple(k)]=low; k[pos]=1; updated[tuple(k)]=high
            nodes=updated
        return nodes[(0,0,0)],torch.cat([cube2c(nodes[key]) for key in HIGH_KEYS],dim=2)
    def forward(self,x,nlevels=3,include_scale=False,discard_level_1=False):
        x,ndim=_as_bcdhw(x)
        original_shape=tuple(x.shape[-3:])
        divisor=2 if self.ext_mode==4 else 4
        if any(size%divisor for size in x.shape[-3:]): raise ValueError("Input spatial dimensions are incompatible with ext_mode")
        low=x; highs=[]; high_shapes=[]; scales=[]
        for level in range(nlevels):
            if level and any(size%(4 if self.ext_mode==4 else 8) for size in low.shape[-3:]):
                pad=1 if self.ext_mode==4 else 2
                for axis in (-3,-2,-1):
                    if low.shape[axis]%(4 if self.ext_mode==4 else 8): low=torch.cat((low.index_select(axis,torch.zeros(pad,dtype=torch.long,device=low.device)),low,low.index_select(axis,torch.full((pad,),low.shape[axis]-1,dtype=torch.long,device=low.device))),axis)
            if level==0 and discard_level_1:
                for axis in (-3,-2,-1):
                    low=filter_axis(low,axis,colfilter,self._f("h0o",low))
                high=None
            elif level==0 and self.h0o.numel()%2==0:
                low,high=self._analysis_level1_even(low)
            else:
                low,high=self._analysis(low,level)
            high_shapes.append(tuple(size // 2 for size in low.shape[-3:]))
            highs.append(None if high is None else _restore(high,ndim))
            if include_scale: scales.append(_restore(low,ndim))
        return Pyramid(_restore(low,ndim),tuple(highs),tuple(scales) if include_scale else None,{"original_shape":original_shape,"high_shapes":tuple(high_shapes)})
    def _synthesis(self,low,high,level):
        if level==0 and self.g0o.numel()%2==0 and high is not None:
            return self._synthesis_level1_even(low,high)
        nodes={(0,0,0):low}
        if high is not None:
            for idx,key in enumerate(HIGH_KEYS): nodes[key]=c2cube(high[:,:,idx*4:(idx+1)*4])
        else:
            for key in HIGH_KEYS: nodes[key]=torch.zeros_like(low)
        for pos,axis in reversed(tuple(enumerate((-3,-2,-1)))):
            updated={}
            for key in list(nodes):
                if key[pos] or key not in nodes: continue
                highkey=list(key); highkey[pos]=1; highkey=tuple(highkey)
                if level==0:
                    value=filter_axis(nodes[key],axis,colfilter,self._f("g0o",low))+filter_axis(nodes[highkey],axis,colfilter,self._f("g1o",low))
                else:
                    value=filter_axis(nodes[key],axis,colifilt,self._f("g0b",low),self._f("g0a",low),positive=self._positive["g0"])+filter_axis(nodes[highkey],axis,colifilt,self._f("g1b",low),self._f("g1a",low),positive=self._positive["g1"])
                reduced=list(key); reduced[pos]=0; updated[tuple(reduced)]=value
            nodes=updated
        return nodes[(0,0,0)]
    def inverse(self,pyramid):
        low,ndim=_as_bcdhw(pyramid.lowpass); highs=[]
        for high in pyramid.highpasses:
            if high is not None: high=high[None,None] if ndim==3 else high[None] if ndim==4 else high
            highs.append(high)
        for level in range(len(highs)-1,-1,-1):
            previous=None
            if level>0:
                previous=highs[level-1].shape[-3:] if highs[level-1] is not None else pyramid.metadata.get("high_shapes",())[level-1]
            low=self._synthesis(low,highs[level],level)
            if previous is not None:
                target=tuple(v*2 for v in previous)
                for axis,size in zip((-3,-2,-1),target):
                    if low.shape[axis]!=size:
                        crop=1 if self.ext_mode==4 else 2; sl=[slice(None)]*5; sl[axis]=slice(crop,-crop); low=low[tuple(sl)]
        original=pyramid.metadata.get("original_shape")
        if original is not None and tuple(low.shape[-3:])!=tuple(original):
            low=low[...,:original[0],:original[1],:original[2]]
        return _restore(low,ndim)
