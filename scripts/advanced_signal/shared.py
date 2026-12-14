"""Locked Czech cohort and reusable report/checkpoint infrastructure."""
from pathlib import Path
import sys
import json

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/advanced_signal'
LOCAL=ROOT/'data/derived/advanced_signal'
sys.path.insert(0,str(ROOT/'scripts/kinematic_engineering'))
sys.path.append(str(LOCAL/'deps'))
import support
from support import cohort, csv, estimator, evaluate, fit, groups, np, paired, pd, scores, sha, signature, write


def checkpoint(phase,key,inputs,calculate):
    path=LOCAL/phase/f'{key}.json'
    if path.exists():
        result=json.loads(path.read_text(encoding='utf8'))
        assert result['signature']==inputs,path
        return result['value']
    value=calculate()
    write(path,dict(signature=inputs,value=value))
    return value


def report(phase,models,tables,method):
    data,_=cohort()
    support.RESULT=OUT
    support.PRIVATE=LOCAL
    models={'Historical':data['baseline'].probability.to_numpy(),**models}
    out=OUT/phase
    sheets=support.export(phase,models,tables)
    table=['| Phương pháp | Macro-F1 | ROC-AUC | Accuracy | Δ F1, CI95% (điểm %) |',
           '| --- | ---: | ---: | ---: | ---: |']
    ci=sheets['Paired_CI'].query('metric == "f1_macro"').set_index('model')
    for row in sheets['OOF'].itertuples():
        q=ci.loc[row.model]
        table.append(f'| {row.model} | {row.f1_macro:.2%} | {row.auc:.2%} | {row.accuracy:.2%} | {100*q.delta:+.2f} [{100*q.low95:+.2f}, {100*q.high95:+.2f}] |')
    text=(f'# {phase} · Advanced signal processing\n\n'+method+'\n\n'+'\n'.join(table)+
          '\n\nChấm trên 258 người, sáu outer fold đã khóa. CI bootstrap ghép cặp theo fold × nhãn, 5.000 lần, điều kiện trên dự đoán đã fit. Các xếp hạng theo outer OOF dùng để mô tả. City/site chỉ dùng cho kiểm toán.\n\n'+
          f'[Excel]({phase}.xlsx) · [CI](Paired_CI.csv) · [Nguồn](Source_audit.csv) · [Biểu đồ](oof.png)\n')
    (out/'REPORT_VI.md').write_text(text,encoding='utf8')
    write(out/'RUN_STATUS.json',dict(status='COMPLETED',n=258,folds=6))


def oof(items):
    data,_=cohort(); result={}
    for item in items:
        test=np.flatnonzero(data['fold']==item['fold'])
        for name,p in item['p'].items():
            target=result.setdefault(name,np.full(258,np.nan))
            assert np.isnan(target[test]).all()
            target[test]=p
    return result
