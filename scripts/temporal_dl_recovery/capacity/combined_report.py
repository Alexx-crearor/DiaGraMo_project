"""Export finished capacity rows and maintain truthful status while fits continue."""
import json

from combined_train import BACKBONE, OUT, PRIVATE, PROFILE, engine
from protocol import LOCAL, cohort, groups, np, pd, write
from study import historical, publish as temporal_publish
from support import csv, paired
import study

def state():
    if not PROFILE.is_file():
        return dict(status='PROFILING')
    profile=json.loads(PROFILE.read_text())
    accepted=[row['model'] for row in profile['measurements'] if row['policy'] is not None]
    done={name:len(list(PRIVATE.glob(f'{name}-[0-5].json'))) for name in accepted}
    finished=bool(done) and all(count==6 for count in done.values())
    return dict(status='COMPLETED' if finished else 'PARTIAL',completed_folds=done,
                expected_folds_per_model=6,not_admitted=[row['model'] for row in profile['measurements']
                                                        if row['policy'] is None])

def read_predictions(name,files):
    p=np.full(258,np.nan)
    curves=[]
    for fold,path in enumerate(files):
        result=json.loads(path.read_text())
        _,ids,_=groups(fold)
        np.testing.assert_array_equal(ids,result['test'])
        p[ids]=result['outer']['p']
        if 'screen' in result:
            curves.extend(dict(model=name,fold=fold,split=tag,selected_epoch=fit['selected_epoch'],
                               lr_choice=result['lr'],**row)
                          for tag,fit in [*enumerate(result['inner']),('outer',result['outer'])]
                          for row in fit['history'])
    assert np.isfinite(p).all()
    return p,curves

def publish():
    status=state()
    write(OUT/'PROGRESS.json',status)
    if status['status']=='PROFILING':
        return
    study.OUT,study.LOCAL=OUT.parent,LOCAL
    y=cohort()[0]['y']
    historic=historical()
    for name in ('B2-D5-T2','B0-Duration-T0','B1-Stroke-T2'):
        files=[LOCAL/f'phase1/{name}-{fold}.json' for fold in range(6)]
        if all(path.is_file() for path in files):
            historic[name],_=read_predictions(name,files)
    all_models={}
    all_curves=[]
    for name,count in status['completed_folds'].items():
        if count!=6:
            continue
        p,curves=read_predictions(name,[PRIVATE/f'{name}-{fold}.json' for fold in range(6)])
        all_models[name]=p
        all_curves.extend(curves)
    if not all_models:
        return
    if status['status']!='COMPLETED':
        for name in all_models:
            path=OUT.parent/f'completed_{name}'/'RUN_STATUS.json'
            if not path.is_file():
                aggregate(f'completed_{name}',{name:all_models[name]},historic,[r for r in all_curves if r['model']==name])
        return
    aggregate(OUT.name,all_models,historic,all_curves)
    write(OUT/'RUN_STATUS.json',status)

def aggregate(folder,models,reference,curves):
    data,_=cohort()
    fm=[]; delta=[]; epochs=[]
    y=data['y']
    for name,p in models.items():
        for fold in range(6):
            _,test,_=groups(fold)
            fm.append(dict(model=name,fold=fold,n=len(test),**engine.measures(y[test],p[test])))
            one=[r for r in curves if r['model']==name and r['fold']==fold and r['split']=='outer']
            epochs.append(dict(model=name,fold=fold,epochs=one[-1]['epoch'],lr=one[-1]['lr_choice'],
                               updates=sum(row['optimizer_updates'] for row in one)))
        for ref,q in {**reference,**{k:v for k,v in models.items() if k!=name}}.items():
            delta.extend(dict(model=name,reference_model=ref,**row)
                         for row in paired(y,data['fold'],p,p>.5,q,q>.5))
    config=json.loads(PROFILE.read_text())
    all_models={**reference,**models}
    view=pd.DataFrame([dict(model=name,**engine.measures(y,p)) for name,p in all_models.items()])
    best=view[view.model.isin(models)].sort_values('f1_macro',ascending=False).iloc[0]
    strongest=str(best.model)
    comparisons=[f"- {r['model']} đối chiếu {r['reference_model']} có Δ Macro-F1 {100*r['delta']:+.2f} điểm % "
                 f"(CI95% [{100*r['low95']:+.2f}, {100*r['high95']:+.2f}])." for r in delta
                 if r['metric']=='f1_macro' and r['model']==strongest]
    text=(f'Thử nghiệm trực tiếp {BACKBONE} kết hợp full T2, các mức dung lượng V3 và quy tắc hội tụ. '
          'Mỗi outer Train chọn LR trong ba inner folds. Chọn epoch theo BCE validation. '
          'Các mức V3 đổi đồng thời width, depth, context và kích thước cửa sổ. Các chênh lệch OOF phản ánh gói cấu hình. '
          f'Trong các mức đã hoàn tất, {strongest} đạt {best.f1_macro:.2%} Macro-F1 và ROC-AUC {best.auc:.2%}. '
          'Thứ hạng OOF dùng để mô tả. Phase 1 dừng theo yêu cầu sau ba nhánh đủ sáu folds. '
          'Các contrast với đối chứng lịch sử phản ánh cả thay đổi huấn luyện và biểu diễn. '
          'Huấn luyện capacity dùng đúng cohort và splits lịch sử, với giới hạn tổng quát hóa theo nguồn như trước.'
          '\n\n'+'\n'.join(comparisons)+'\n\n[Xem giao thức](../COMBINED_PROTOCOL_VI.md)')
    profile=[dict(model=entry['model'],**row) for entry in config['measurements'] for row in entry['attempts']]
    temporal_publish(folder,all_models,dict(Nested_OOF=view,Fold_metrics=fm,Paired_models=delta,
                      Learning_curves=curves,Selected_epochs=epochs,GPU_profile=profile),text,False)

if __name__=='__main__':
    publish()
