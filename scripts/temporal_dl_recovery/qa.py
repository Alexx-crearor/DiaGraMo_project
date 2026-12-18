"""Development-only parity, coverage, gradients, resume and GPU profiling gate."""
import json
import time

from protocol import LOCAL,OUT,DEVICE,PHASES,cohort,groups,input_batch,input_normalizer,make_model,np,torch,write
from recovery_train import Paused, amp, attempt, execution, gpu_status, train_fit
from raw_temporal_v2_common import gpu_worker, seed_all, sync
from raw_temporal_v2_lite_common import awake_during_session

def check():
    seed_all(42)
    a,b=groups(0)[2][0]
    y=cohort()[0]['y']
    tiny=np.array([a[y[a]==0][0],a[y[a]==1][0]])
    labels=torch.as_tensor(y,device=DEVICE,dtype=torch.float32)
    checks=[]
    profiles=[]
    for name in (*PHASES['phase1'],*PHASES['phase2']):
        settings=execution(name)
        norm=input_normalizer(name,a)
        model=make_model(name,settings['checkpoint'],settings['chunk']).to(DEVICE)
        optimizer=torch.optim.AdamW(model.parameters(),lr=.001)
        scale=torch.amp.GradScaler('cuda',enabled=settings['amp'] and DEVICE=='cuda',init_scale=256.)
        model.eval()
        full,points,windows=input_batch(name,tiny,norm)
        m=full.get('valid',full.get('sample_mask'))
        with torch.no_grad():
            prediction=model(full)
            altered=dict(full,x=full['x'].masked_fill(~m[:,None],317.))
            torch.testing.assert_close(prediction,model(altered),rtol=0,atol=3e-6)
            single,_,_=input_batch(name,tiny[:1],norm)
            torch.testing.assert_close(prediction[:1],model(single),rtol=0,atol=1e-4)
            if settings['amp']:
                with amp(True):
                    mixed=model(full).float().sigmoid()
                torch.testing.assert_close(prediction.float().sigmoid(),mixed,rtol=0,atol=.005)
            if name.startswith(('E3','E4','E5')):
                original,detail=model(full,return_details=True)
                model.window_chunk=137
                mod,info=model(full,return_details=True)
                torch.testing.assert_close(original,mod,rtol=0,atol=2e-5)
                torch.testing.assert_close(detail['retained_tokens'],info['retained_tokens'])
                model.window_chunk=256
                model.token_count=8
                different,changed=model(full,return_details=True)
                assert changed['retained_tokens'].sum()>detail['retained_tokens'].sum()
                assert (different-original).abs().max()>1e-6
                model.token_count=4
                length=m.sum(1)
                position=torch.arange(m.shape[1],device=m.device)[None,:]
                rev=(length[:,None]-1-position).clamp_min(0)
                backwards=full['x'].gather(2,rev[:,None].expand_as(full['x']))
                backwards=backwards.masked_fill(~m[:,None],0.)
                order_changed=model(dict(full,x=backwards))
                assert (order_changed-original).abs().max()>1e-6
                if not name.startswith('E5'):
                    task_of_window=full['task'][full['stroke']]
                    changed_input=full['x'].masked_fill((task_of_window==0)[:,None,None],0.)
                    _,task_edit=model(dict(full,x=changed_input),return_details=True)
                    torch.testing.assert_close(detail['task'][0,1:],task_edit['task'][0,1:],rtol=0,atol=2e-6)
                durations=full['relation'].clone()
                durations[:,2]*=2
                assert (model(dict(full,relation=durations))-original).abs().max()>1e-6
        del full,altered,single
        model.train()
        if DEVICE=='cuda':
            torch.cuda.reset_peak_memory_stats()
        started=time.perf_counter()
        stats=attempt(model,name,tiny,norm,labels,optimizer,scale,settings['micro'],settings['amp'])
        sync()
        elapsed=time.perf_counter()-started
        grads={k:float(v.grad.norm()) for k,v in model.named_parameters() if v.grad is not None}
        if name.startswith(('E3','E4','E5')):
            stages=['cnn','token_encoder','window_time','stroke_encoder','chunk_exchange','chunk_fuse','stroke_meta','head']
            if name.startswith('E5'):
                stages+=['task_projection','cross_task']
            for prefix in stages:
                assert any(k.startswith(prefix) and v>0 for k,v in grads.items()),(name,prefix)
        assert np.isfinite(stats[:2]).all() and stats[4:]==[points,windows] and not stats[3]
        assert grads and np.isfinite(list(grads.values())).all()
        profiles.append(dict(model=name,seconds=elapsed,windows=windows,points=points,windows_per_second=windows/elapsed,
                             updates=1,peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20 if DEVICE=='cuda' else 0,
                             peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20 if DEVICE=='cuda' else 0,**gpu_status()))
        checks.append(dict(model=name,check='full coverage, masking, isolation, gradients, numerical stability',passed=True))
        if name.startswith(('E3','E4','E5')):
            checks.append(dict(model=name,check='token count, valid-only order, duration, computational chunk parity',passed=True))
        del model,optimizer,norm,scale
        if DEVICE=='cuda':
            torch.cuda.empty_cache()
        print(name,'profiled',round(elapsed,2),flush=True)
    name=PHASES['phase2'][-1]
    settings=execution(name)
    norm=input_normalizer(name,tiny)
    model=make_model(name,settings['checkpoint'],settings['chunk']).to(DEVICE)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.005)
    scale=torch.amp.GradScaler('cuda',enabled=settings['amp'] and DEVICE=='cuda',init_scale=256.)
    model.train()
    losses=[]
    for iteration in range(50):
        record=attempt(model,name,tiny,norm,labels,optimizer,scale,1,settings['amp'])
        losses.append(record[0]/len(tiny))
        if np.mean(losses[-4:])<.20:
            break
    assert min(losses)<.30 and min(losses)<.5*losses[0], losses
    checks.append(dict(model=name,check='tiny participant overfit',passed=True,updates=len(losses),
                       initial_bce=losses[0], best_bce=min(losses)))
    print('tiny overfit',len(losses),min(losses),flush=True)
    name=PHASES['phase1'][0]
    settings=execution(name)
    one=b[:2]
    resume_train=a[:10]
    first=train_fit(name,0,'qa-direct',resume_train,one,2,False,float('inf'),settings)
    try:
        train_fit(name,0,'qa-resume',resume_train,one,2,False,float('inf'),settings,step_limit=1)
    except Paused as pause:
        assert 'epoch 1 offset 8' in str(pause)
    else:
        raise AssertionError('Expected a pause inside epoch one')
    resumed=train_fit(name,0,'qa-resume',resume_train,one,2,False,float('inf'),settings)
    np.testing.assert_array_equal(first['p'],resumed['p'])
    checks.append(dict(model=name,check='exact interrupted/resumed output inside epoch 1 after eight participants',passed=True))
    assert not set(tiny)&set(b)
    directory=OUT/'QA'
    directory.mkdir(parents=True,exist_ok=True)
    import pandas as pd
    pd.DataFrame(checks).to_csv(directory/'Checks.csv',index=False)
    pd.DataFrame(profiles).to_csv(directory/'GPU_profile.csv',index=False)
    write(directory/'RUN_STATUS.json',dict(status='COMPLETED',scope='inner_train_development',checks=len(checks)))
    write(LOCAL/'qa_details.json',dict(checks=checks,profiles=profiles))

if __name__=='__main__':
    with gpu_worker(),awake_during_session():
        check()
