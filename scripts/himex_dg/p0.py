"""Reproduce the historical pipeline and audit its fixed participant OOF errors."""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from common import LOCAL, OUT, ROOT, csv, inputs, measures, np, paired, pd, workbook, write
from shortcut_audit.core import align, baseline_modules, sha


def main():
    data = inputs()
    ids, y, x, folds = (data[key] for key in ('ids', 'y', 'X', 'fold'))
    p = np.zeros(len(y))
    evaluate, prepare = baseline_modules()
    model = evaluate.classifiers(42)['LightGBM']
    recorded = json.loads((ROOT/'results/cv/settings.json').read_text())['classifiers']['LightGBM']
    assert model.get_params() == recorded
    fold_rows = []
    for fold in range(6):
        test = folds == fold
        pipeline = evaluate.build_pipeline('LightGBM', model)
        pipeline.fit(x[~test], y[~test])
        p[test] = pipeline.predict_proba(x[test])[:, 1]
        fold_rows.append(dict(fold=fold, n=int(test.sum()), **measures(y[test], p[test], p[test]>.5)))
        print(f'P0 replay fold {fold}: {test.sum()} participants', flush=True)
    np.testing.assert_allclose(p, data['baseline'].probability, atol=1e-12, rtol=0)
    audit = ROOT/'results/data_audit_v3'
    cohort = align(pd.read_csv(audit/'audit_cohort.csv'), ids)
    np.testing.assert_array_equal(cohort.label, y)
    np.testing.assert_array_equal(cohort.fold, folds)
    tasks = data['schema']['tasks']
    inventory = pd.read_csv(audit/'merged_recording_inventory.csv').query('included == True')
    counts = inventory.groupby('task').participant_id.nunique().reindex(tasks)
    assert counts.eq(258).all() and len(inventory) == 258*len(tasks) and len(tasks)==14
    registry = pd.DataFrame(dict(task=tasks, participants=counts.to_numpy(), kinematic_columns=74))
    base = p>.5
    errors = pd.DataFrame(dict(participant_id=ids, label=y, fold=folds, probability=p, prediction=base.astype(int)))
    errors['direction'] = np.select([(y==0)&base,(y==1)&~base], ['false_positive','false_negative'], default='correct')
    summary = pd.DataFrame([dict(model='Historical LightGBM', n=len(y), **measures(y,p,base))])
    complementary, cis = [], []
    for model_name, q, hard in [('replay',p,base), ('historical_T2', *reference('T2', ids, y, folds)),
                                ('historical_motor', *reference('motor', ids, y, folds))]:
        complementary.append(dict(model=model_name, both_wrong=int(((hard!=y)&(base!=y)).sum()),
                                   corrected=int(((hard==y)&(base!=y)).sum()), regressed=int(((hard!=y)&(base==y)).sum())))
        cis.extend(dict(model=model_name, **row) for row in paired(y, folds, q, hard, p, base))
    source_rows = []
    controls = pd.read_csv(audit/'metadata_shortcut_control.csv')
    for field in ['id_city','id_school_ppp']:
        control = align(controls[controls.control.eq(field)], ids)
        np.testing.assert_array_equal(control.label, y)
        np.testing.assert_array_equal(control.fold, folds)
        mixed = cohort.groupby(field).label.transform('nunique').eq(2).to_numpy()
        by_source = cohort.assign(error=base!=y).groupby(field).agg(n=('label','size'), n1=('label','sum'), errors=('error','sum'))
        source_rows.append(dict(field=field, sources=len(by_source), mixed_sources=int(by_source.query('0 < n1 < n').shape[0]),
                                mixed_n=int(mixed.sum()), mixed_errors=int((mixed&(base!=y)).sum()),
                                source_only_f1=measures(y,control.probability.to_numpy(),control.probability.to_numpy()>.5)['f1_macro'],
                                **{f'mixed_{key}': val for key,val in measures(y[mixed],p[mixed],base[mixed]).items()}))
    out = OUT/'P0'
    out.mkdir(parents=True, exist_ok=True)
    csv(LOCAL/'P0/oof.csv', errors)
    csv(LOCAL/'P0/errors.csv', errors[errors.direction.ne('correct')])
    sheets = dict(Metrics=summary, Folds=pd.DataFrame(fold_rows), Task_registry=registry,
                  Error_complementarity=pd.DataFrame(complementary), Paired_CI=pd.DataFrame(cis),
                  Source_controls=pd.DataFrame(source_rows))
    for name, frame in sheets.items():
        csv(out/f'{name}.csv', frame)
    workbook(out/'P0.xlsx', sheets)
    fp = int((errors.direction=='false_positive').sum())
    fn = int((errors.direction=='false_negative').sum())
    fig, ax = plt.subplots(figsize=(6, 3.4), layout='constrained')
    ax.bar(['False positive', 'False negative'], [fp,fn], color=['#247493','#a94c36'])
    ax.set(ylabel='Participants', title='Historical Kinematic LightGBM OOF errors')
    fig.savefig(out/'oof_errors.png', dpi=170)
    plt.close(fig)
    protected = ['data/derived/kinematic.npz','data/derived/schema.json','results/cv/fold_assignments.csv',
                 'results/cv/kinematic__LightGBM.oof.csv','results/cv/settings.json',
                 'results/data_audit_v3/merged_recording_inventory.csv']
    write(out/'CONFIG.json', dict(seed=42, fixed_threshold=.5, replay_atol=1e-12, model=recorded,
                                  protected={path:sha(ROOT/path) for path in protected}))
    (out/'REPORT_VI.md').write_text(f'''# P0 · Dataset audit và baseline\n\nĐã tái lập 258 dự đoán Kinematic LightGBM với sai số tối đa 10⁻¹². Macro-F1 {summary.f1_macro.iat[0]:.2%}, Accuracy {summary.accuracy.iat[0]:.2%}, ROC-AUC {summary.auc.iat[0]:.2%}. Có {fp} false positives và {fn} false negatives. Cohort có 115/143 người theo nhãn `group`, 14 task đủ ở mọi người và sáu fold 43 người. Baseline này dùng cấu hình lịch sử cố định. Các phase chọn mô hình sẽ dùng inner CV.\n\nBảng đối chiếu kiểm tra chồng lấp lỗi với T2 và motor-aware lịch sử trên cùng ID, lớp và fold. OOF và danh sách ca sai được lưu local. CI ghép cặp dùng 5.000 lần bootstrap theo fold × nhãn và điều kiện trên các mô hình đã fit.\n\nĐối chứng city/site chỉ phục vụ kiểm toán. [Bảng theo nguồn](Source_controls.csv) ghi điểm source-only và kết quả LightGBM trong phần dữ liệu có overlap. [Permutation có điều kiện đã chạy cho chính baseline này](../../motor_representation_confounds/PERMUTATION_SUMMARY.csv). Thiếu overlap giới hạn diễn giải theo nguồn.\n\n[Bảng Excel](P0.xlsx) · [Task registry](Task_registry.csv) · [Bảng lỗi](Error_complementarity.csv) · [Biểu đồ](oof_errors.png)\n''', encoding='utf8')
    write(out/'RUN_STATUS.json', dict(status='COMPLETED', folds=6, participants=258, recordings=len(inventory)))


def reference(name, ids, y, folds):
    path = ROOT/'data/derived/temporal_preprocessing_source_audit/fits/T2' if name=='T2' else ROOT/'data/derived/motor_representation_confounds/fixed_oof'
    frame = align(pd.concat([pd.read_csv(path/f'fold{fold}/oof.csv') for fold in range(6)]), ids)
    np.testing.assert_array_equal(frame.label, y)
    np.testing.assert_array_equal(frame.fold, folds)
    p = frame.probability.to_numpy()
    return p, p>.5


if __name__ == '__main__':
    main()
