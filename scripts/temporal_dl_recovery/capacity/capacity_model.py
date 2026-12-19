"""Capacity scaling of the inner-selected temporal hierarchy."""
from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from repair import groups, adjacent_groups, positions, mean, reduce, aggregate

@dataclass(frozen=True)
class Design:
    window:int
    width:int
    cnn_blocks:int
    stride:int
    tokens:int
    layers:int
    heads:int
    ffn:int
    context:int
    epochs:int

DESIGNS={
    'V3-Small':Design(256,64,3,2,4,2,4,256,32,150),
    'V3-Base':Design(512,128,6,2,8,4,4,512,64,200),
    'V3-Large':Design(1024,256,6,2,16,6,8,1024,128,200),
}

class Encoder(nn.Module):
    def __init__(self,d,relative=False):
        super().__init__()
        self.d=d
        self.input_norm=nn.LayerNorm(d.width)
        self.qkv=nn.Linear(d.width,3*d.width)
        self.projection=nn.Linear(d.width,d.width)
        self.feedforward=nn.Sequential(nn.LayerNorm(d.width),nn.Linear(d.width,d.ffn),nn.GELU(),
                                     nn.Dropout(.1),nn.Linear(d.ffn,d.width))
        self.drop=nn.Dropout(.1)
        self.relative_scale=nn.Parameter(torch.zeros(5,d.heads)) if relative else None

    def forward(self,x,mask,relation=None):
        B,L,D=x.shape
        H=self.d.heads
        clean=x.masked_fill(~mask[:,:,None],0.)
        q,k,v=self.qkv(self.input_norm(clean)).reshape(B,L,3,H,D//H).permute(2,0,3,1,4)
        safe=mask.clone()
        safe[:,0]|=~safe.any(1)
        attention_mask=safe[:,None,None,:]
        if self.relative_scale is not None:
            start,end,duration,cx,cy,pen,_=relation.float().unbind(-1)
            fields=[start[:, :, None]-start[:,None,:],start[:,:,None]-end[:,None,:],
                    cx[:,:,None]-cx[:,None,:],cy[:,:,None]-cy[:,None,:],
                    duration[:,:,None]-duration[:,None,:]]
            bias=torch.stack([field.sign()*field.abs().log1p()/4 for field in fields],-1)
            attention_mask=(bias@self.relative_scale).permute(0,3,1,2).to(q.dtype).contiguous()
            attention_mask=attention_mask.masked_fill(~safe[:,None,None,:],-1e4)
        values=F.scaled_dot_product_attention(q,k,v,attn_mask=attention_mask,dropout_p=.1 if self.training else 0.)
        hidden=clean+self.drop(self.projection(values.transpose(1,2).reshape(B,L,D)))
        return (hidden+self.drop(self.feedforward(hidden))).masked_fill(~mask[:,:,None],0.)

class ConvEncoder(nn.Module):
    def __init__(self,design,multiscale):
        super().__init__()
        kernels=(5,13,29) if multiscale else (7,)
        channels=design.width//len(kernels)
        self.stems=nn.ModuleList(nn.Conv1d(21,channels,k,stride=design.stride,padding=k//2) for k in kernels)
        self.mix=nn.Conv1d(channels*len(kernels),design.width,1)
        self.blocks=nn.ModuleList()
        for i in range(design.cnn_blocks):
            dilation=2**(i%3)
            self.blocks.append(nn.Sequential(
                nn.Conv1d(design.width,design.width,3,padding=dilation,dilation=dilation,groups=design.width),
                nn.GELU(),nn.Conv1d(design.width,design.width,1)))
        self.design=design

    def forward(self,x,valid):
        x=x.masked_fill(~valid[:,None],0.)
        mask=valid[:,::self.design.stride]
        h=self.mix(torch.cat([F.gelu(conv(x)) for conv in self.stems],dim=1)).masked_fill(~mask[:,None],0.)
        for block in self.blocks:
            h=(h+block(h)).masked_fill(~mask[:,None],0.)
        count=mask.sum(1).clamp_min(1)
        k=self.design.tokens
        slot=torch.arange(h.shape[-1],device=h.device)[None,:]*k//count[:,None]
        bins=(slot[:,None,:]==torch.arange(k,device=h.device)[None,:,None])&mask[:,None]
        totals=bins.sum(-1)
        values=bins.to(h.dtype)@h.transpose(1,2)
        return values.float()/totals.clamp_min(1)[:,:,None],totals

class CapacityModel(nn.Module):
    def __init__(self,design,backbone,window_chunk,checkpointing):
        super().__init__()
        self.design=design
        self.backbone=backbone
        self.window_chunk=window_chunk
        self.checkpointing=checkpointing
        self.rich=backbone.startswith('E5')
        multiscale=backbone.startswith(('E4','E5'))
        self.cnn=ConvEncoder(design,multiscale)
        self.local=Encoder(design)
        self.strokes=nn.ModuleList(Encoder(design,multiscale) for _ in range(design.layers))
        self.exchange=Encoder(design)
        self.feedback=nn.Linear(2*design.width,design.width)
        self.meta=nn.Linear(7,design.width)
        self.task_embedding=nn.Embedding(14,design.width)
        self.statistics=nn.Linear(4*design.width+2,design.width) if self.rich else None
        self.cross=Encoder(design) if self.rich else None
        self.task_score=None if self.rich else nn.Linear(design.width,1)
        readout=14*design.width if self.rich else design.width
        self.head=nn.Sequential(nn.LayerNorm(readout),nn.Linear(readout,2*design.width),
                               nn.GELU(),nn.Dropout(.1),nn.Linear(2*design.width,1))

    def run(self,func,*args):
        if self.training and self.checkpointing and torch.is_grad_enabled():
            return checkpoint(func,*args,use_reentrant=False)
        return func(*args)

    def forward(self,b):
        d=self.design
        outputs=[]
        for start in range(0,len(b['x']),self.window_chunk):
            frame=slice(start,start+self.window_chunk)
            values,counts=self.run(self.cnn,b['x'][frame],b['valid'][frame])
            outputs.append((values,counts))
        values,counts=(torch.cat(pieces) for pieces in zip(*outputs))
        valid=counts>0
        values=values+.1*positions(d.tokens,d.width,values.device)
        values=self.run(self.local,values,valid)
        # Bin contextual window tokens into ordered stroke slots over physical sample progress.
        token_offset=(torch.arange(d.tokens,device=values.device)+.5)/d.tokens-.5
        valid_count=b['valid'].sum(1).float()
        stroke_count=reduce(valid_count,b['stroke'],len(b['task']))
        phase=b['phase'][:,None]+token_offset[None,:]*valid_count[:,None]/stroke_count[b['stroke'],None]
        token_index=(phase*d.tokens).long().clamp(0,d.tokens-1)+b['stroke'][:,None]*d.tokens
        size=len(b['task'])*d.tokens
        mass=reduce(counts.float().flatten(),token_index.flatten(),size).reshape(-1,d.tokens)
        vectors=reduce((values*counts[:,:,None]).reshape(-1,d.width),token_index.flatten(),size)
        vectors=vectors.reshape(-1,d.tokens,d.width)/mass.clamp_min(1)[:,:,None]
        active=mass>0
        vectors=vectors+.1*positions(d.tokens,d.width,vectors.device)
        # Interact across all retained positions of each stroke before the stroke readout.
        vectors=self.run(self.local,vectors,active)
        stroke=mean(vectors,active)
        relation=b['relation'].float()
        stroke=stroke+self.meta(relation.sign()*relation.abs().log1p()/4)
        rows=groups(b['task_cpu'],d.context)
        indices=torch.as_tensor(rows,device=stroke.device)
        present=indices>=0
        gather=indices.clamp_min(0)
        encoded=stroke[gather]+.1*positions(d.context,d.width,stroke.device)
        for layer in self.strokes:
            encoded=self.run(layer,encoded,present,relation[gather])
        summary=mean(encoded,present)
        neighbors=torch.as_tensor(adjacent_groups(b['task_cpu'][rows[:,0]]),device=stroke.device)
        cross=self.run(self.exchange,summary[neighbors.clamp_min(0)],neighbors>=0)[:,1]
        encoded=(encoded+self.feedback(torch.cat([summary,cross],1))[:,None])[present]
        task_idx=b['task']
        n=14*b['n']
        duration=relation[:,2].clamp_min(0)
        count=reduce(torch.ones_like(duration),task_idx,n)
        task=aggregate(encoded,task_idx,torch.ones_like(duration),n)
        if self.rich:
            weighted=aggregate(encoded,task_idx,duration.clamp_min(1e-4),n)
            maximum=encoded.new_full((n,d.width),-torch.inf).scatter_reduce(
                0,task_idx[:,None].expand(-1,d.width),encoded,reduce='amax').nan_to_num(neginf=0.)
            std=(aggregate((encoded-task[task_idx]).square(),task_idx,torch.ones_like(duration),n)+1e-8).sqrt()
            start=duration.new_full((n,),torch.inf).scatter_reduce(0,task_idx,relation[:,0],reduce='amin')
            end=duration.new_full((n,),-torch.inf).scatter_reduce(0,task_idx,relation[:,1],reduce='amax')
            task=self.statistics(torch.cat([task,weighted,maximum,std,(end-start).clamp_min(0).log1p()[:,None],
                                            count.log1p()[:,None]],1))
        task=task.reshape(-1,14,d.width)+self.task_embedding.weight
        mask=count.reshape(-1,14)>0
        if self.rich:
            participant=self.run(self.cross,task,mask).flatten(1)
        else:
            weights=self.task_score(task).squeeze(-1).masked_fill(~mask,-1e4).softmax(1)*mask
            participant=(task*weights[:,:,None]).sum(1)
        return self.head(participant).flatten()
