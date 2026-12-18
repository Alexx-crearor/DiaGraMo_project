"""Recheck D5 token equivalence and recover historical diagnostics from saved artifacts."""
from protocol import ROOT, OUT, cohort, np, pd
from support import csv

def main():
    source=ROOT/'results/temporal_engineering'
    coverage=pd.read_csv(source/'D5_Pilot/Cohort_coverage.csv')
    curves=pd.read_csv(source/'D5/Learning_curves.csv')
    last=curves[(curves.inner==-1)&curves.model.eq('All windows matched')]
    rows=[]
    for fold,group in last.groupby('fold'):
        group=group.sort_values('epoch')
        rows.append(dict(fold=int(fold),first_bce=group.train_loss.iloc[0],last_bce=group.train_loss.iloc[-1],
                         last_epoch=int(group.epoch.max()),epoch_delta=group.train_loss.diff().iloc[-1],
                         updates=int(group.optimizer_steps.sum()),
                         full_samples=int(group.sampled_points.sum()),full_windows=int(group.sampled_windows.sum())))
    rng=np.random.default_rng(42)
    values=rng.normal(size=(32,32))
    valid=np.arange(32)<27
    baseline=values[valid].mean(0)
    numeric=[]
    for count in (1,2,4,8,16):
        ids=np.arange(32)*count//32
        pieces=[values[(ids==i)&valid] for i in range(count)]
        pooled=sum((piece.sum(0) for piece in pieces),np.zeros(32))/valid.sum()
        np.testing.assert_allclose(pooled,baseline,rtol=0,atol=1e-14)
        numeric.append(dict(window_tokens=count,valid_samples=int(valid.sum()),
                            max_abs_delta=float(abs(pooled-baseline).max())))
    out=OUT/'QA'
    csv(out/'D5_historical_curves.csv',pd.DataFrame(rows))
    csv(out/'D5_pooling_equivalence.csv',pd.DataFrame(numeric))
    shares=coverage.query("statistic == 'point_fraction'").set_index('coverage')['median']
    full=last.sampled_points.eq(last.available_points).all() and last.sampled_windows.eq(last.available_windows).all()
    assert bool(full)
    pilot=pd.read_csv(source/'D5_Pilot/GPU_pilot.csv').set_index('model')
    original=pilot.loc['All windows']
    long=pilot.loc['All windows long context (pilot)']
    audit=f'''# DiaGraMo · Audit và kiểm tra kỹ thuật

D5 full lịch sử có {int(original.parameters):,} tham số. Panel6 và Panel12 giữ trung vị {shares.loc['6']:.2%} và {shares.loc['12']:.2%} số điểm. Đối chứng full có đủ điểm và cửa sổ trong tất cả epoch đã lưu. BCE train ở epoch đầu và cuối của từng fold có trong bảng. Validation ở Phase 1 dùng inner folds để kiểm tra liệu kéo dài huấn luyện có cải thiện tổng quát hóa.

Phép tính D5 cho một stroke token gộp tổng CNN theo số mẫu qua mọi bin. Khi dùng cùng mask, tổng qua các bin bằng phép lấy mean trực tiếp. Kiểm tra số học với 1/2/4/8/16 bin khớp đến sai số làm tròn. Mô hình sửa đưa nhiều token qua attention trước khi gộp.

Context 64 stroke của D5 chỉ được benchmark trong nghiên cứu trước. Pilot full cũ ghi {original.allocated_mib:.0f} MiB với context 4 và {long.allocated_mib:.0f} MiB với context 64. Kết quả đầu tiên không chứng minh context dài cải thiện độ chính xác. QA của nhánh mới dùng riêng dữ liệu inner Train và không chọn mô hình từ kết quả Test.

[Kiểm tra QA](Checks.csv) · [GPU](GPU_profile.csv) · [D5 lịch sử](D5_historical_curves.csv) · [Tương đương pooling](D5_pooling_equivalence.csv) · [Protocol](../PROTOCOL_VI.md)
'''
    (out/'REPORT_VI.md').write_text(audit,encoding='utf8')

if __name__=='__main__':
    main()
