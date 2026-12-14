"""Stroke-aware tokens, SDPA context and alternative participant readouts."""
from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from model import Recipe, WindowEncoder
from study import np


@dataclass(frozen=True)
class Scale:
    dim: int = 32
    heads: int = 2
    stride: int = 4
    window_tokens: int = 4
    stroke_tokens: int = 1
    context: int = 4
    readout: str = 'pool'
    coverage: str = '6'
    dropout: float = .1


class Attention(nn.Module):
    def __init__(self,size,heads,dropout):
        super().__init__()
        self.norm=nn.LayerNorm(size)
        self.qkv=nn.Linear(size,3*size)
        self.project=nn.Linear(size,size)
        self.heads=heads
        self.drop=dropout

    def forward(self,x,valid):
        b,t,d=x.shape
        normalized=self.norm(x)
        q,k,v=self.qkv(normalized).reshape(b,t,3,self.heads,d//self.heads).permute(2,0,3,1,4)
        safe=valid.clone()
        safe[:,0]|=~safe.any(1)
        out=F.scaled_dot_product_attention(q,k,v,attn_mask=safe[:,None,None,:],
                                           dropout_p=self.drop if self.training else 0.)
        return (x+self.project(out.transpose(1,2).reshape(b,t,d))).masked_fill(~valid[:,:,None],0.)


def mean_pool(x,valid,axis):
    return (x*valid.unsqueeze(-1)).sum(axis)/valid.sum(axis).clamp_min(1).unsqueeze(-1)


def grouped_sum(value,index,n):
    return value.new_zeros((n,)+value.shape[1:]).index_add(0,index,value)


def chunk_indices(tasks,context):
    starts=np.r_[0,np.flatnonzero(np.diff(tasks))+1,len(tasks)]
    chunks=[]
    for a,b in zip(starts[:-1],starts[1:]):
        idx=np.arange(a,b)
        for j in range(0,len(idx),context):
            row=np.full(context,-1,dtype='int64')
            row[:len(idx[j:j+context])]=idx[j:j+context]
            chunks.append(row)
    return np.stack(chunks)


class ScalingModel(nn.Module):
    def __init__(self,config,checkpointing=False):
        super().__init__()
        assert config.window_tokens%config.stroke_tokens==0 and config.dim%config.heads==0
        d=config.dim
        self.cfg=config
        self.checkpointing=checkpointing
        self.local=WindowEncoder(Recipe(dim=d,stride=config.stride,tokens=config.window_tokens))
        # This model only uses the pre-pooling convolution map.
        del self.local.position,self.local.scorer
        position=torch.arange(config.stroke_tokens,dtype=torch.float32)[:,None]
        frequency=torch.exp(-torch.arange(0,d,2,dtype=torch.float32)*9.21/d)
        sincos=torch.stack(((position*frequency).sin(),(position*frequency).cos()),-1).flatten(1)
        self.register_buffer('stroke_pos',.02*sincos)
        self.stroke_time=nn.Linear(3,d)
        self.attention=Attention(d,config.heads,config.dropout)
        self.task_id=nn.Parameter(torch.empty(14,d))
        self.cross=Attention(d,config.heads,config.dropout) if config.readout=='cross_flat' else None
        self.task_score=nn.Linear(d,1) if config.readout=='pool' else None
        self.output=nn.Linear(d if config.readout=='pool' else 14*d,1)
        self.norm=nn.LayerNorm(d)
        self.dropout=nn.Dropout(config.dropout)
        nn.init.normal_(self.task_id,std=.02)

    def local_tokens(self,x,valid):
        h,m=self.local.feature_map(x,valid)
        k=self.cfg.window_tokens
        at=torch.arange(h.shape[-1],device=x.device)*k//h.shape[-1]
        bins=(at[None,:]==torch.arange(k,device=x.device)[:,None])[None]&m[:,None]
        count=bins.sum(-1)
        token=bins.to(h.dtype)@h.transpose(1,2)
        token=token.float()/count.clamp_min(1)[:,:,None]
        return token,count,h.mean(-1).float()

    def forward(self,b,trace=False):
        c=self.cfg
        x,valid=b['x'],b['valid']
        block=192 if self.checkpointing else 512
        outputs=[]
        for a in range(0,len(x),block):
            z,m=x[a:a+block],valid[a:a+block]
            outputs.append(checkpoint(self.local_tokens,z,m,use_reentrant=False,preserve_rng_state=False)
                           if self.checkpointing and self.training else self.local_tokens(z,m))
        tokens,counts,summary=map(torch.cat,zip(*outputs))
        window_present=counts>0
        width=(torch.arange(c.window_tokens,device=x.device)+.5)/c.window_tokens
        phase=(b['rank'][:,None]+width)/b['span'][:,None]
        bin_index=(phase*c.stroke_tokens).long().clamp_max(c.stroke_tokens-1)
        stroke_index=(b['stroke'][:,None]*c.stroke_tokens+bin_index).flatten()
        stroke_size=len(b['task'])*c.stroke_tokens
        stroke_mass=grouped_sum(counts.float().flatten(),stroke_index,stroke_size).reshape(-1,c.stroke_tokens)
        window=(tokens*counts[:,:,None]).reshape(-1,c.dim)
        stroke=grouped_sum(window,stroke_index,stroke_size).reshape(-1,c.stroke_tokens,c.dim)
        stroke=stroke/stroke_mass.clamp_min(1)[:,:,None]
        stroke_present=stroke_mass>0
        stroke=stroke+self.stroke_pos+self.stroke_time(b['meta'])[:,None]
        index=torch.as_tensor(chunk_indices(b['task_np'],c.context),device=x.device)
        safe=index.clamp_min(0)
        mask=(index>=0)[:,:,None]&stroke_present[safe]
        sections=stroke[safe].flatten(1,2)
        contextual=self.attention(sections,mask.flatten(1)).reshape(*mask.shape,c.dim)
        # Map each nonpadding stroke slot back in stable input order.
        ordered=contextual[index>=0]
        reps=mean_pool(ordered,stroke_present,1)
        mass=stroke_present.sum(1).float()
        task_mass=grouped_sum(mass,b['task'],14*b['n'])
        task=grouped_sum(reps*mass[:,None],b['task'],14*b['n'])/task_mass.clamp_min(1)[:,None]
        present=task_mass.reshape(b['n'],14)>0
        task=self.norm(task.reshape(b['n'],14,c.dim)+self.task_id)
        if self.cross is not None:
            task=self.cross(task,present)
        if c.readout=='pool':
            logits=self.task_score(task).squeeze(-1).masked_fill(~present,-1e4)
            weights=logits.softmax(-1)*present
            readout=(task*weights[:,:,None]).sum(1)
        else:
            readout=task.masked_fill(~present[:,:,None],0.).flatten(1)
        prediction=self.output(self.dropout(readout)).flatten()
        if not trace:
            return prediction
        info=dict(window=tokens,window_present=window_present,cnn=summary,stroke=stroke,
                  stroke_present=stroke_present,context=ordered,task=task,task_present=present,readout=readout,
                  attention_slots=int(mask.numel()),active_attention=int(mask.sum()),
                  attention_tensor=tuple(sections.shape))
        return prediction,info
