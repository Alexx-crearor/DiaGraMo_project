"""Layerwise decoding of motion measures on held-out participants."""
import torch
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from scaling_data import batch, train_normalizer
from scaling_model import ScalingModel, grouped_sum, mean_pool
from raw_temporal_v2_common import DEVICE
from study import np

TARGETS=('path_length','duration','speed_rms','acceleration_rms','contact_pressure_mean')


def physical(x,valid):
    def linear(z):
        return z.sign()*z.abs().expm1()
    xy=linear(x[:,:,:2])
    transitions=(valid[:,1:]&valid[:,:-1])
    distance=(torch.linalg.vector_norm(xy[:,1:]-xy[:,:-1],dim=-1)*transitions).sum(1)
    last=valid.sum(1).clamp_min(1)-1
    i=torch.arange(len(x),device=x.device)
    duration=(linear(x[i,last,5])-linear(x[:,0,5])).clamp_min(0.)
    motor=valid&(x[:,:,13]>.5)
    accel=valid&(x[:,:,14]>.5)
    contact=valid&(x[:,:,7]>.5)
    energy=(linear(x[:,:,10]).square()*motor).sum(1)
    accel_energy=(linear(x[:,:,11:13]).square().sum(2)*accel).sum(1)
    pressure=(linear(x[:,:,2])*contact).sum(1)
    return torch.stack((distance,duration,energy,accel_energy,pressure,motor.sum(1),accel.sum(1),contact.sum(1)),1)


def values(a):
    return torch.stack((a[:,0],a[:,1],(a[:,2]/a[:,5].clamp_min(1)).sqrt(),
                        (a[:,3]/a[:,6].clamp_min(1)).sqrt(),a[:,4]/a[:,7].clamp_min(1)),1).clamp_min(0.).log1p()


def masked_flat(x,valid):
    return x.masked_fill(~valid[:,:,None],0.).flatten(1)


@torch.inference_mode()
def matrices(model,policy,indices,norm):
    datasets={}
    micro=min(3,policy['micro'])
    for i in range(0,len(indices),micro):
        rows=indices[i:i+micro]
        b=batch(rows,model.cfg.coverage,DEVICE,norm)
        _,z=model(b,trace=True)
        a=physical(b['raw'],b['valid'])
        st=grouped_sum(a,b['stroke'],len(b['task']))
        ta=grouped_sum(st,b['task'],14*b['n'])
        pe=ta.reshape(b['n'],14,-1).sum(1)
        present=z['task_present'].flatten()
        raw_mean=mean_pool(b['x'].transpose(1,2),b['valid'],1)
        panels={
            'Raw window channel means':(raw_mean,a),
            'CNN mean':(z['cnn'],a),
            'Retained window tokens':(masked_flat(z['window'],z['window_present']),a),
            'Retained stroke tokens':(masked_flat(z['stroke'],z['stroke_present']),st),
            'Contextual stroke tokens':(masked_flat(z['context'],z['stroke_present']),st),
            'Task embeddings':(z['task'].reshape(14*b['n'],-1)[present],ta[present]),
            'Participant readout':(z['readout'],pe),
        }
        for name,(features,target) in panels.items():
            datasets.setdefault(name,[]).append((features.float().cpu().numpy(),values(target).cpu().numpy()))
    return {name:tuple(np.concatenate(series) for series in zip(*chunks)) for name,chunks in datasets.items()}


def run_probes(config,path,policy,train,validation):
    model=ScalingModel(config,policy['checkpoint']).to(DEVICE).eval()
    model.local.force_gemm=policy.get('gemm',False)
    state=torch.load(path,map_location=DEVICE,weights_only=False)
    assert state['fitted_indices']==train.tolist()
    model.load_state_dict(state['model'])
    norm=train_normalizer(train,DEVICE)
    a=matrices(model,policy,train[::max(1,len(train)//32)][:32],norm)
    b=matrices(model,policy,validation[::max(1,len(validation)//24)][:24],norm)
    rows=[]
    for stage,(x,y) in a.items():
        test,truth=b[stage]
        reg=make_pipeline(StandardScaler(),Ridge(alpha=10.)).fit(x,y)
        p=reg.predict(test)
        for i,name in enumerate(TARGETS):
            rows.append(dict(stage=stage,target=name,train_items=len(x),validation_items=len(test),dim=x.shape[1],
                             r2=float(r2_score(truth[:,i],p[:,i])),
                             mae_log_physical=float(mean_absolute_error(truth[:,i],p[:,i]))))
    return rows
