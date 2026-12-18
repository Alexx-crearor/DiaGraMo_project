"""Repair the local-to-stroke-to-task hierarchy without dropping any window."""
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from model import Recipe, WindowEncoder
from protocol import np
from diagramo.temporal_v2.multiscale import MultiScaleLocal, RelativeStrokeBlock

D=32

def groups(ids, length):
    cuts=np.r_[0,np.flatnonzero(np.diff(ids))+1,len(ids)]
    flat=np.arange(len(ids))
    rows=[]
    for start,end in zip(cuts[:-1],cuts[1:]):
        for i in range(start,end,length):
            rows.append(np.pad(flat[i:min(i+length,end)],(0,max(0,i+length-end)),constant_values=-1))
    return np.stack(rows)

def adjacent_groups(ids):
    # Chunk summaries pass messages through neighbors without an unbounded quadratic mask.
    local=np.arange(len(ids))
    left=np.maximum(local[:,None]+np.array([-1,0,1]),0).clip(max=len(ids)-1)
    return np.where((ids[left]==ids[:,None]) & (abs(left-local[:,None])==np.array([1,0,1])),left,-1)

def positions(n, width, device):
    slots=torch.arange(n,device=device,dtype=torch.float32)[:,None]
    omega=torch.exp(-torch.arange(0,width,2,device=device,dtype=torch.float32)*9.21/width)
    return torch.stack(((slots*omega).sin(),(slots*omega).cos()),-1).flatten(1)

def mean(x, mask):
    return (x*mask[:,:,None]).sum(1)/mask.sum(1).clamp_min(1)[:,None]

def reduce(x,index,n):
    return x.new_zeros((n,)+x.shape[1:]).index_add(0,index,x)

def aggregate(x,index,weights,n):
    total=reduce(weights,index,n)
    return reduce(x*weights[:,None],index,n)/total.clamp_min(1e-6)[:,None]

class Block(nn.Module):
    def __init__(self, relative=False):
        super().__init__()
        self.relative=relative
        self.norm=nn.LayerNorm(D)
        self.qkv=nn.Linear(D,3*D)
        self.out=nn.Linear(D,D)
        self.ff=nn.Sequential(nn.LayerNorm(D),nn.Linear(D,2*D),nn.GELU(),nn.Dropout(.1),nn.Linear(2*D,D))
        self.dropout=nn.Dropout(.1)
        self.bias=nn.Sequential(nn.Linear(7,8),nn.Tanh(),nn.Linear(8,2)) if relative else None
        self.use_time=self.use_spatial=True
        self.index_only=False

    def forward(self,x,present,meta=None):
        batch,seq,_=x.shape
        clean=x.masked_fill(~present[:,:,None],0.)
        q,k,v=self.qkv(self.norm(clean)).reshape(batch,seq,3,2,D//2).permute(2,0,3,1,4)
        safe=present.clone()
        safe[:,0]|=~safe.any(1)
        attn_mask=safe[:,None,None,:]
        if self.relative:
            pair=RelativeStrokeBlock.pair_features(self,meta.float())
            attn_mask=self.bias(pair).permute(0,3,1,2).to(q.dtype).contiguous()
            attn_mask=attn_mask.masked_fill(~safe[:,None,None,:],-1e4)
        h=F.scaled_dot_product_attention(q,k,v,attn_mask=attn_mask,dropout_p=.1 if self.training else 0.)
        h=clean+self.dropout(self.out(h.transpose(1,2).reshape(batch,seq,D)))
        h=h+self.dropout(self.ff(h))
        return h.masked_fill(~present[:,:,None],0.)

class Repaired(nn.Module):
    def __init__(self,name,checkpointing=True,window_chunk=256,token_count=4,context=32,pooling='duration_stats'):
        super().__init__()
        assert token_count in (2,4,8,16) and context in (32,64)
        self.window_chunk=window_chunk
        self.use_checkpoint=checkpointing
        self.token_count=token_count
        self.context=context
        self.multiscale=name.startswith(('E4','E5'))
        self.duration=name.startswith('E5')
        self.pooling=pooling
        self.cnn=MultiScaleLocal(D) if self.multiscale else WindowEncoder(Recipe(dim=D,stride=4,tokens=token_count))
        if not self.multiscale:
            del self.cnn.position,self.cnn.scorer
        self.token_encoder=Block()
        self.window_time=nn.Linear(2,D)
        self.stroke_encoder=Block(relative=self.multiscale)
        self.chunk_exchange=Block()
        self.chunk_fuse=nn.Linear(2*D,D)
        self.stroke_meta=nn.Linear(7,D)
        self.task_id=nn.Embedding(14,D)
        self.task_projection=nn.Linear(4*D+2,D) if self.duration else None
        self.cross_task=Block() if self.duration else None
        self.pool_score=nn.Linear(D,1) if not self.duration else None
        width=14*D if self.duration else D
        self.head=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,64),nn.GELU(),nn.Dropout(.1),nn.Linear(64,1))

    def local(self,x,valid):
        mask=valid.sum(1) if self.multiscale else valid
        h,valid_cnn=self.cnn.feature_map(x,mask)
        bins=torch.arange(h.shape[-1],device=x.device)*self.token_count//h.shape[-1]
        assignments=(bins[None,:]==torch.arange(self.token_count,device=x.device)[:,None])[None]&valid_cnn[:,None]
        count=assignments.sum(-1)
        token=(assignments.to(h.dtype)@h.transpose(1,2)).float()/count.clamp_min(1)[:,:,None]
        present=count>0
        token=token+.15*positions(self.token_count,D,x.device)
        encoded=self.token_encoder(token,present)
        return mean(encoded,present), present.sum(1)

    def convolve(self,x,valid):
        outputs=[]
        for i in range(0,len(x),self.window_chunk):
            args=(x[i:i+self.window_chunk],valid[i:i+self.window_chunk])
            outputs.append(checkpoint(self.local,*args,use_reentrant=False) if self.training and self.use_checkpoint
                           else self.local(*args))
        return tuple(torch.cat(v) for v in zip(*outputs))

    def forward(self,batch,return_details=False):
        x,valid=batch['x'],batch['valid']
        windows,token_counts=self.convolve(x,valid)
        stroke_idx,task_idx,relation=batch['stroke'],batch['task'],batch['relation'].float()
        rank=batch['rank'].float()
        duration=relation[:,2].clamp_min(0)
        windows=windows+self.window_time(torch.stack((rank.log1p(),batch['span'].float().log1p()),1))
        stroke=aggregate(windows,stroke_idx,valid.sum(1).float(),len(task_idx))
        times=relation.sign()*relation.abs().log1p()
        stroke=stroke+self.stroke_meta(times/4)
        rows=groups(batch['task_np'],self.context)
        indices=torch.as_tensor(rows,device=x.device)
        present=indices>=0
        safe=indices.clamp_min(0)
        context=stroke[safe]+.1*positions(self.context,D,x.device)
        args=(context,present,relation[safe])
        if self.training and self.use_checkpoint:
            context=checkpoint(self.stroke_encoder,*args,use_reentrant=False)
        else:
            context=self.stroke_encoder(*args)
        summary=mean(context,present)
        chunk_tasks=batch['task_np'][rows[:,0]]
        neighbors=torch.as_tensor(adjacent_groups(chunk_tasks),device=x.device)
        exchange=self.chunk_exchange(summary[neighbors.clamp_min(0)],neighbors>=0)[:,1]
        context=context+self.chunk_fuse(torch.cat((summary,exchange),1))[:,None]
        contextual=context[present]
        assert len(contextual)==len(stroke)
        n=14*batch['n']
        count=reduce(torch.ones_like(duration),task_idx,n)
        task=aggregate(contextual,task_idx,torch.ones_like(duration),n)
        if self.duration:
            active=duration.clamp_min(1e-4)
            weighted=aggregate(contextual,task_idx,active,n)
            maxima=contextual.new_full((n,D),-torch.inf).scatter_reduce(
                    0,task_idx[:,None].expand(-1,D),contextual,reduce='amax').nan_to_num(neginf=0.)
            var=aggregate((contextual-task[task_idx]).square(),task_idx,torch.ones_like(duration),n)
            task_start=duration.new_full((n,),torch.inf).scatter_reduce(
                0,task_idx,relation[:,0],reduce='amin')
            task_end=duration.new_full((n,),-torch.inf).scatter_reduce(
                0,task_idx,relation[:,1],reduce='amax')
            task_duration=(task_end-task_start).clamp_min(0.)
            if self.pooling=='mean_stats':
                weighted=task
            elif self.pooling=='duration':
                task, maxima, var=weighted, torch.zeros_like(maxima), torch.zeros_like(var)
            task=self.task_projection(torch.cat((weighted,task,maxima,(var+1e-8).sqrt(),
                            task_duration.log1p()[:,None],count.log1p()[:,None]),1))
        task=task.reshape(-1,14,D)+self.task_id.weight
        task_mask=count.reshape(-1,14)>0
        if self.duration:
            task=self.cross_task(task,task_mask)
            person=task.flatten(1)
        else:
            scores=self.pool_score(task).squeeze(-1).masked_fill(~task_mask,-1e4)
            person=(task*scores.softmax(1)[:,:,None]*task_mask[:,:,None]).sum(1)
        logits=self.head(person).flatten()
        return (logits,dict(retained_tokens=token_counts,window=windows,stroke=contextual,task=task,person=person)) if return_details else logits
