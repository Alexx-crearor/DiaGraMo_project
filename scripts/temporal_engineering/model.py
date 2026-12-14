"""Compact, mask-preserving local CNN and task-level attention readout."""
from dataclasses import dataclass, replace
import torch
from torch import nn
from torch.nn import functional as F

from panels import normalizer
from study import np

CONVOLUTION_OVERRIDE=None


@dataclass(frozen=True)
class Recipe:
    lr: float = .001
    decay: float = .001
    dropout: float = .1
    batch: int = 8
    dim: int = 32
    heads: int = 2
    loss: str = 'bce'
    schedule: str = 'cosine'
    warmup: int = 2
    clip: float = 1.
    window: int = 128
    window_count: int = 6
    tokens: int = 4
    stride: int = 4
    pool: str = 'learned'
    channels: str = 'all'
    augmentation: bool = False


def convolution(layer,x,gemm):
    if not gemm:
        return layer(x)
    padding=layer.padding[0]
    width=layer.kernel_size[0]
    patches=F.pad(x,(padding,padding)).unfold(-1,width,layer.stride[0])
    patches=patches.transpose(1,2).flatten(2)
    return F.linear(patches,layer.weight.flatten(1),layer.bias).transpose(1,2).contiguous()


class WindowEncoder(nn.Module):
    def __init__(self, recipe):
        super().__init__()
        d = recipe.dim
        self.stride = recipe.stride
        self.first = nn.Conv1d(21,d,7,stride=self.stride,padding=3)
        self.second = nn.Conv1d(d,d,5,padding=2)
        self.token_count = recipe.tokens
        self.position = nn.Parameter(torch.zeros(recipe.tokens,d))
        self.scorer = nn.Linear(d,1)
        self.force_gemm = False
        nn.init.normal_(self.position,std=.02)

    def feature_map(self, x, mask):
        clean = x.masked_fill(~mask[:,None],0.)
        valid = mask[:,::self.stride]
        gemm=self.force_gemm or (x.is_cuda and valid.numel()>24000)
        if CONVOLUTION_OVERRIDE is not None:
            gemm=CONVOLUTION_OVERRIDE=='gemm'
        h = F.gelu(convolution(self.first,clean,gemm)).masked_fill(~valid[:,None],0.)
        h = (h + F.gelu(convolution(self.second,h,gemm))).masked_fill(~valid[:,None],0.)
        return h,valid

    def forward(self,x,mask):
        h,valid=self.feature_map(x,mask)
        index=(torch.arange(h.shape[-1],device=h.device)*self.token_count//h.shape[-1])
        membership=(index[None,:]==torch.arange(self.token_count,device=h.device)[:,None])
        membership=membership[None]&valid[:,None]
        count=membership.sum(-1)
        tokens=(membership.to(h.dtype)@h.transpose(1,2))/count.clamp_min(1)[:,:,None]
        tokens=tokens+self.position
        present=count>0
        weights=self.scorer(tokens).squeeze(-1).masked_fill(~present,-1e4).softmax(-1)*present
        return (tokens*weights[:,:,None]).sum(1)


class TemporalModel(nn.Module):
    def __init__(self, recipe):
        super().__init__()
        d=recipe.dim
        self.recipe=recipe
        self.local=WindowEncoder(recipe)
        self.time=nn.Linear(4,d)
        self.order=nn.Parameter(torch.zeros(12,d))
        self.attention=nn.MultiheadAttention(d,recipe.heads,dropout=recipe.dropout,batch_first=True)
        self.window_score=nn.Linear(d,1)
        self.task_id=nn.Parameter(torch.zeros(14,d))
        self.task_score=nn.Linear(d,1)
        self.norm=nn.LayerNorm(d)
        self.dropout=nn.Dropout(recipe.dropout)
        self.head=nn.Linear(d,1)
        nn.init.normal_(self.order,std=.02)
        nn.init.normal_(self.task_id,std=.02)

    def pool(self,x,present,scorer):
        if self.recipe.pool=='max':
            h=x.masked_fill(~present[:,:,None],-1e4).amax(1)
            return h*present.any(1)[:,None]
        if self.recipe.pool=='mean':
            weights=present/present.sum(1,keepdim=True).clamp_min(1)
        else:
            weights=scorer(x).squeeze(-1).masked_fill(~present,-1e4).softmax(1)*present
        return (x*weights[:,:,None]).sum(1)

    def forward(self,x,valid,timing,details=False):
        b,t,w,c,l=x.shape
        present=valid.any(-1).reshape(b*t,w)
        h=self.local(x.reshape(-1,c,l), valid.reshape(-1,l)).reshape(b*t,w,-1)
        h=h+self.time(timing.reshape(b*t,w,4))+self.order[:w]
        clean=h.masked_fill(~present[:,:,None],0.)
        safe=present.clone()
        safe[:,0]|=~safe.any(1)
        attn=self.attention(clean,clean,clean,key_padding_mask=~safe,need_weights=False)[0]
        task=self.pool(self.norm(clean+attn),present,self.window_score).reshape(b,t,-1)+self.task_id
        task_present=present.any(-1).reshape(b,t)
        person=self.pool(task,task_present,self.task_score)
        logit=self.head(self.dropout(person)).squeeze(-1)
        return (logit,person) if details else logit


CHANNELS = {'no_pressure':(2,), 'no_derivatives':tuple(range(8,15)), 'no_explicit_clock':(5,6,15,16,17,18,19)}


class Batches:
    def __init__(self, arrays, train, recipe, device):
        self.raw,self.length,self.timing,stats,_=arrays
        self.recipe,self.device=recipe,device
        self.mean,self.scale=(torch.as_tensor(a,device=device) for a in normalizer(stats,train))
        self.width=recipe.window
        self.windows=np.arange(0,12,12//recipe.window_count)

    def __call__(self, at, training=False):
        width,device=self.width,self.device
        index=(at[:,None,None],np.arange(14)[None,:,None],self.windows[None,None,:])
        x=torch.as_tensor(self.raw[:,:,:,:width][index],device=device,dtype=torch.float32)
        length=torch.as_tensor(self.length[index],device=device)
        valid=torch.arange(width,device=device)<length[:,:,:,None]
        timing=torch.as_tensor(self.timing[index],device=device).log1p()/4
        if self.recipe.augmentation and training:
            x=physical_view(x,.06)
        x=((x-self.mean)/self.scale).clamp(-10.,10.)
        if self.recipe.channels!='all':
            x[...,list(CHANNELS[self.recipe.channels])]=0.
            if self.recipe.channels=='no_explicit_clock':
                timing=timing.clone()
                timing[..., [0,1,3]]=0.
        return x.masked_fill(~valid[...,None],0.).transpose(-1,-2).contiguous(),valid,timing


def physical_view(x,gain):
    """Rotate linked physical vectors and perturb only pressure gain."""
    x=x.clone()
    shape=(x.shape[0],)+(1,)*(x.ndim-2)
    angle=torch.randn(shape,device=x.device)*gain
    cos,sin=angle.cos(),angle.sin()
    for i,j in ((0,1),(8,9),(11,12)):
        a,b=x[...,i],x[...,j]
        aa,bb=a.sign()*a.abs().expm1(),b.sign()*b.abs().expm1()
        u,v=cos*aa-sin*bb,sin*aa+cos*bb
        x[...,i]=u.sign()*u.abs().log1p()
        x[...,j]=v.sign()*v.abs().log1p()
    x[...,2]=(x[...,2].expm1()*torch.exp(angle)).log1p()
    return x
