"""Isolate numerical sensitivity of the completed A2 Grid and Clock fits."""
from study import ROOT, OUT, cohort, csv, groups, np, paired, pd, publish, scores
from support import estimator, evaluate
from benchmark import BLOCKS, block_matrix


def model(a, x, y):
    fit = evaluate().build_pipeline('LightGBM', estimator()).fit(x[a], y[a])
    return fit


def main():
    data, _ = cohort()
    b = {key: block_matrix(key, BLOCKS) for key in ('grid','clock')}
    x = {k: np.column_stack((data['X'], v)) for k,v in b.items()}
    old = pd.read_csv(ROOT / 'data/derived/advanced_signal/A2/oof.csv')
    results = {f'{a} fit / {b} input':np.zeros(258) for a in x for b in x}
    shifts, features = [], []
    offset = 0
    for block, width in zip(BLOCKS, (4,8,5,4,5,10)):
        count = 14 * (2*width+1)
        g,c = (b[key][:,offset:offset+count] for key in ('grid','clock'))
        offset += count
        diff = abs(g-c)
        relative = diff / np.maximum(1, np.maximum(abs(g),abs(c)))
        features.append(dict(block=block, columns=count, changed_fraction=float(np.mean(diff>0)),
                             relative_median=float(np.median(relative)), relative_q99=float(np.quantile(relative,.99)),
                             relative_max=float(relative.max()), fraction_over_1e3=float(np.mean(relative>.001))))
    for fold in range(6):
        train, test, _ = groups(fold)
        for fit_view in x:
            trained = model(train,x[fit_view],data['y'])
            base_leaves = trained[-1].predict(trained[:-1].transform(x[fit_view][test]), pred_leaf=True)
            for input_view in x:
                columns = x[input_view][test]
                p = trained.predict_proba(columns)[:,1]
                key = f'{fit_view} fit / {input_view} input'
                results[key][test] = p
                other_leaves = trained[-1].predict(trained[:-1].transform(columns), pred_leaf=True)
                shifts.append(dict(fold=fold,model=key, changed_leaf_fraction=float(np.mean(base_leaves!=other_leaves))))
    for key in x:
        historic = old.loc[old.model.eq(f'K+all:{key}')].set_index('participant_id').loc[data['ids']]
        np.testing.assert_allclose(historic.probability,results[f'{key} fit / {key} input'],rtol=0,atol=1e-10)
    comparisons = []
    base = results['grid fit / grid input']
    for name,p in results.items():
        comparisons.extend(dict(model=name, flips=int(((p>.5)!=(base>.5)).sum()),
                                mean_abs_probability_shift=float(np.mean(abs(p-base))), **row)
                           for row in paired(data['y'],data['fold'],p,p>.5,base,base>.5))
    full = results['clock fit / clock input']
    sw = results['grid fit / clock input']
    y = data['y']
    diff = next(row for row in comparisons if row['model']=='clock fit / clock input' and row['metric']=='f1_macro')
    narrative = (f"Tái lập A2 Grid và Clock từ cùng cache. Grid đạt {scores(y,base)['f1_macro']:.2%}, Clock đạt "
                 f"{scores(y,full)['f1_macro']:.2%}. Δ {100*diff['delta']:+.2f} điểm % với CI95% "
                 f"[{100*diff['low95']:+.2f}, {100*diff['high95']:+.2f}]. Đổi đầu vào sang Clock với cây Grid "
                 f"đóng băng cho {scores(y,sw)['f1_macro']:.2%} và đổi {int(((sw>.5)!=(base>.5)).sum())} quyết định. "
                 "Làm tròn timestamp thay đổi nội suy, đạo hàm và thứ tự các giá trị gần bằng nhau. "
                 "Các phép so sánh cây đóng băng đo việc vượt ngưỡng split. Hai lần fit riêng còn có thể chọn split và đường đi khác. "
                 "Đây là kiểm tra độ nhạy số học của A2 trên cùng cohort. Không dùng kết quả để chọn preprocessing Temporal.")
    publish('Grid_Clock',results,dict(Feature_precision=features,Leaf_changes=shifts,vs_Grid=comparisons),narrative,False)


if __name__=='__main__':
    main()
