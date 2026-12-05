"""Refresh the Vietnamese phase report from measured aggregate outputs."""
import json

import pandas as pd

from common import OUT
from temporal_preprocessing_source_audit.report import percent, table


def read(name, **kwargs):
    path = OUT/f'{name}.csv'
    return pd.read_csv(path, **kwargs) if path.is_file() else pd.DataFrame()


def main():
    models = read('RETRAINED_MODEL_METRICS')
    paired = read('RETRAINED_PAIRED_COMPARISON')
    status = json.loads((OUT/'RUN_STATUS.json').read_text(encoding='utf8'))
    probe = read('SOURCE_PROBE_VALIDATION', dtype={'group': str})
    motor = read('MOTION_FIDELITY_STROKE')
    rese = read('RESAMPLING_VALIDATION')
    intervals = read('RESAMPLING_DT_DISTRIBUTION')
    group = read('GROUP_DECISION_SENSITIVITY', dtype={'label': str})
    phase = status['phase2']
    metrics = table(['Mô hình', 'Fold', 'n OOF', 'Accuracy', 'Macro-F1', 'ROC-AUC', 'Balanced accuracy'],
                    [(r.experiment, f'{r.folds}/6', r.n, *(percent(getattr(r,k)) for k in
                      ('accuracy','f1_macro','auc','balanced_accuracy'))) for r in models.itertuples()])
    pair = paired[paired.source.eq('all') & paired.metric.eq('f1_macro')]
    comparison = table(['So sánh', 'Fold', 'n', 'F1 đối chứng', 'Δ điểm %', 'CI 95%'],
        [(f'{r.experiment} − {r.reference}',f'{r.folds}/6',r.n,percent(r.reference_value),percent(r.delta),
          f'[{percent(r.low95)} đến {percent(r.high95)}]') for r in pair.itertuples()])
    pending = models[models.experiment.isin(['T1','T2']) & models.folds.lt(6)].experiment.tolist()
    finding = ('Mức thay đổi Macro-F1 trên toàn cohort còn chờ dự đoán đủ sáu fold cho ' + ', '.join(pending) + '.'
               if pending else 'Cả hai biến thể có đủ sáu fold. Các chênh lệch ghép cặp và CI 95% nằm dưới đây.')
    for r in pair[pair.reference.eq('T0') & pair.folds.eq(6)].itertuples():
        direction = ('CI chứa 0.' if r.low95 <= 0 <= r.high95 else
                     'CI nằm trên 0.' if r.low95 > 0 else 'CI nằm dưới 0.')
        finding += f' {r.experiment} chênh {percent(r.delta)} điểm phần trăm so với T0 trên cùng 258 người. {direction}'
    coverage = []
    for name in ['T1','T2']:
        for fold in status['experiments'][name]['fixed_recipe']:
            coverage.append((name, fold['fold'], fold['status'], fold.get('epochs_completed',0), fold.get('optimizer_steps','—')))
    progress = table(['Biến thể','Fold','Trạng thái','Epoch hoàn tất','Bước optimizer'], coverage)
    src_table = 'Đang tính đối chứng hoán vị và ma trận nhầm lẫn.'
    src_text = ''
    if len(probe):
        pooled = probe[probe.fold.eq('pooled') & probe.status.eq('complete')]
        cells = pooled[pooled.method.eq('logistic')]
        controls = pooled.set_index(['representation','target','group','method'])
        rows = []
        for r in cells.itertuples():
            baseline = controls.loc[(r.representation,r.target,r.group,'train_majority')]
            null = controls.loc[(r.representation,r.target,r.group,'permuted_feature_alignment')]
            rows.append((r.target,r.group,r.representation,r.n,r.classes,r.unseen_test,percent(r.accuracy),
                         percent(r.f1_macro),percent(r.balanced_accuracy),percent(baseline.f1_macro),
                         f'[{percent(null.f1_macro_null_low95)} đến {percent(null.f1_macro_null_high95)}]',
                         f'{null.f1_macro_null_upper_tail:.2f}'))
        src_table = table(['Đích','Group','Đầu vào','n','Lớp','Test thiếu lớp Train','Acc.','Macro-F1','Bal. acc.',
                           'F1 đa số','95% F1 hoán vị','Tỷ lệ đuôi trên'], rows)
        key = ('T0','id_school_ppp','0')
        model = controls.loc[(*key,'logistic')]
        null = controls.loc[(*key,'permuted_feature_alignment')]
        src_text = (f'Trong group 0 tại City 1, embedding T0 có Macro-F1 {percent(model.f1_macro)}% và '
                    f'balanced accuracy {percent(model.balanced_accuracy)}%. Cận trên 95% của Macro-F1 hoán vị là '
                    f'{percent(null.f1_macro_null_high95)}%. Kết quả đo mức nhận diện site của một probe tuyến tính.')
    phys = 'Phân tích theo stroke đang chờ đủ cohort.'
    retention = ''
    if len(motor) and len(rese):
        picked = motor[motor.task.eq('all') & motor.metric.isin(['samples','duration','path_length','velocity_rms',
                    'acceleration_rms','jerk_rms','pressure_sd','xy_hf_rms','pressure_hf_rms'])]
        phys = table(['Biến thể so T1','Đại lượng','Stroke có cặp','Stroke thay đổi','Tỷ số trung vị giữa người (%)'],
                     [(r.experiment,r.metric,r.n_strokes,r.changed_strokes,percent(r.median_ratio)) for r in picked.itertuples()])
        index = picked.set_index(['experiment','metric'])
        cadence = rese[rese.experiment.eq('T2') & rese.metric.eq('samples')].iloc[0]
        stroke = index.loc[('T2','samples')]
        retention = (f'T2 đổi số mẫu ở {int(cadence.changed)}/{int(cadence.n_recordings)} recording và '
                     f'{int(stroke.changed_strokes)}/{int(stroke.n_strokes)} stroke hợp lệ. '
                     f'T2 giữ {percent(index.loc[("T2","path_length"),"median_ratio"])}% độ dài quỹ đạo, '
                     f'{percent(index.loc[("T2","velocity_rms"),"median_ratio"])}% velocity RMS và '
                     f'{percent(index.loc[("T2","acceleration_rms"),"median_ratio"])}% acceleration RMS. '
                     f'T3 giữ {percent(index.loc[("T3","path_length"),"median_ratio"])}% độ dài quỹ đạo '
                     f'nhưng còn {percent(index.loc[("T3","jerk_rms"),"median_ratio"])}% jerk RMS. '
                     f'Đổi riêng công thức đạo hàm từ T0 sang T1 cho tỷ số RMS gia tốc T0/T1 là '
                     f'{percent(index.loc[("raw_T0_formula","acceleration_rms"),"median_ratio"])}%. '
                     'Các mức suy giảm ở bậc cao là lý do để xếp T3 sau T1 và T2.')
        if len(intervals):
            bin5 = intervals.query('task == "all" and scope == "contact_dt" and bin == "4.5_to_5.5ms"').set_index('experiment')
            retention += (f' Tỷ lệ Δt tiếp xúc trong khoảng 4,5–5,5 ms tăng từ '
                          f'{percent(bin5.loc["T1","fraction"])}% lên {percent(bin5.loc["T2","fraction"])}%. '
                          'Thời lượng, đầu–cuối segment và chuyển trạng thái bút khớp trên toàn cohort.')
    sensitivity = 'Đang tổng hợp thay đổi quyết định của các lượt T4 lưu sẵn.'
    concentration = ''
    if len(group):
        selected = group[group.scope.eq('all') & group.label.eq('all')]
        sensitivity = table(['Can thiệp trên T0','n','Đổi nhãn','Sửa đúng','Đổi sang sai','Δ accuracy (điểm %)'],
            [(r.experiment,r.n,int(r.label_switches),int(r.corrected),int(r.regressed),percent(r.accuracy-r.t0_accuracy))
             for r in selected.itertuples()])
        city = group[group.experiment.eq('T4_scale') & group.scope.eq('id_city') & group.label.eq('all')].set_index('source')
        scope = city.loc[['city1','city4']]
        notes = [f'{k} {int(r.label_switches)}/{int(r.n)} ({percent(r.label_switches/r.n)}%)' for k,r in scope.iterrows()]
        concentration = ('Với can thiệp pressure/scale, hai city có cỡ mẫu lớn nhất có tỷ lệ đổi quyết định ' +
                         ' và '.join(notes) + '. Tỷ lệ theo city còn phản ánh khác biệt thành phần nhãn.')
    links = [f'[{file}]({file})' for file in ('SOURCE_PROBE_VALIDATION.csv','SOURCE_PROBE_CONFUSION.csv','SOURCE_PROBE_SUPPORT.csv')
             if (OUT/file).is_file()]
    if (OUT/'figures'/'source_probe_validation.svg').is_file():
        links.append('[Biểu đồ source probe](figures/source_probe_validation.svg)')
    link_motion_files = ('MOTION_FIDELITY.csv','RESAMPLING_VALIDATION.csv','RESAMPLING_DT_DISTRIBUTION.csv','figures/synthetic_signal.svg')
    motion_links = ' · '.join(f'[{file}]({file})' for file in link_motion_files if (OUT/file).is_file())
    group_links = '[Bảng theo nguồn và nhãn](GROUP_DECISION_SENSITIVITY.csv)' if (OUT/'GROUP_DECISION_SENSITIVITY.csv').is_file() else ''
    body = f'''# DiaGraMo · Kiểm chứng preprocessing Temporal và thông tin nguồn

Phân tích thăm dò trên 258 người, với sáu outer fold cố định seed 42. Đã có **{phase['complete_fits']}/12** fold ưu tiên hoàn tất, gồm T1 {phase['T1']}/6 và T2 {phase['T2']}/6. T0 tái sử dụng OOF lịch sử. [Báo cáo trước](REPORT_PHASE1_VI.md) · [Trạng thái](RUN_STATUS.json)

## 1. Preprocessing có cải thiện Temporal sau huấn luyện lại không?

{finding}

{metrics}

{comparison}

Các tỷ lệ trong bảng là %. Các dòng có dưới sáu fold chỉ dùng những người Test đã có dự đoán. CI percentile dùng 5.000 lần lấy mẫu ghép theo người trong từng fold × nhãn và điều kiện trên các model đã fit. Trọng số, kiến trúc, AdamW, batch và 28 epoch giữ theo cấu hình khóa. Chuẩn hóa học từ Train trên moment tính trước khi lưu cache float16. Mốc đầu phiên tái sử dụng T1 fold 0 và xác minh checkpoint fold 1 tại 12/28 epoch, bước 345. Test được dùng để tính metric sau epoch 28. [Audit giao thức](PHASE2_PROTOCOL_AUDIT.csv) · [Từng fold](RETRAINED_FOLD_METRICS.csv) · [So sánh ghép](RETRAINED_PAIRED_COMPARISON.csv) · [Biểu đồ F1](figures/retrained_temporal_macro_f1.svg) · [Biểu đồ CI](figures/retrained_temporal_paired_ci.svg)

{progress}

## 2. Biểu diễn có giữ thông tin vận động không?

{retention}

{phys}

Stroke được ghép theo đầu–cuối và trạng thái pen-down của segment hợp lệ T1. `raw_T0_formula` dùng cùng mẫu và cùng segment với T1 để cô lập công thức gia tốc. T2 thay lưới 5 ms, còn T3 áp dụng smoothing trên lưới T1. RMS phổ dùng lưới phân tích chung 400 mẫu mỗi đơn vị giây nguồn, detrend tuyến tính và cửa sổ Hann trong dải 20–80 chu kỳ mỗi giây nguồn. Phổ chỉ tính trên stroke dài ít nhất 0,32 giây có ít nhất 33 mẫu. Tỷ số lấy trung vị stroke trong từng người rồi lấy trung vị giữa người. Phân tích tần số còn chịu ảnh hưởng nội suy và thiếu chuẩn độc lập về chuyển động thật. Biểu đồ recording tạo cục bộ dùng ba tác vụ khóa trước, chọn recording có số mẫu trung vị theo task, chọn stroke tiếp xúc dài nhất và hiển thị tối đa giây đầu. {motion_links}

## 3. Embedding có thông tin liên quan nguồn không?

{src_text}

{src_table}

Group 0 chỉ có City 1, nên city thiếu hỗ trợ để đánh giá. Trong mỗi group, probe giữ nguồn có ít nhất sáu người và thống kê nguồn hiếm/thiếu trong Train riêng. Cùng người và nhãn nguồn được dùng cho quality và từng embedding đủ sáu encoder. Mỗi encoder đọc cache đúng fold, checkpoint có hash và danh sách Train/Test khớp. Probe fit imputer, scaler và logistic trên Train. Đối chứng hoán vị xáo thứ tự hàng đặc trưng trong từng fold × group, giữ nguyên nhãn và biên Train/Test, rồi fit lại probe trong 99 lần. Các khoảng là phân bố đối chứng có điều kiện trên cohort và encoder đã fit. {' · '.join(links)}

## 4. Dấu hiệu nguồn có ảnh hưởng đến dự đoán group không?

{sensitivity}

{concentration}

Đối chiếu T4 dùng dự đoán ngoài fold của T0 đóng băng trên đúng người. T4 scale bỏ pressure và chuẩn hóa bán kính tọa độ trước khi dựng đạo hàm và tâm segment. T4 clock thay clock vật lý, đạo hàm theo thời gian, cờ clock, biên do clock và metadata quan hệ. Những can thiệp này cũng đổi tín hiệu mang thông tin vận động. Kết quả định lượng độ nhạy của quyết định khi thay đầu vào. Cơ chế mô hình khai thác nguồn vẫn chưa xác định. Bảng theo từng nguồn và nhãn dùng ngưỡng mô tả tối thiểu sáu người. {group_links}

## 5. Điều gì đã được xác minh và còn cần hỏi tác giả?

Liên hệ source–label đã được xác nhận, với Cramér V khoảng 0,947 theo city và 0,957 theo site. Dấu hiệu trong tín hiệu và embedding được đánh giá thăm dò. Cần hỏi tác giả về thiết bị và firmware theo phiên, phiên bản xuất dữ liệu, cấu hình lấy mẫu/hiệu chuẩn, giao thức ghi và tuyển mẫu phân theo site. Nguyên nhân phần cứng, cơ chế shortcut trong classifier và khả năng tổng quát hóa ngoài nguồn cần dữ liệu bổ sung. [Bảng liên hệ nguồn và nhãn](../data_audit_v3/source_label_contingency.csv)

## 6. Hướng nghiên cứu tiếp theo

Giữ Kinematic (Macro-F1 OOF lịch sử 84,72%) làm mốc nội bộ và dùng Temporal cho đối chiếu T1/T2 cùng trọng số kiến trúc. Tập trung xác minh metadata và thu cohort có đủ hai nhãn trong mỗi nguồn. Ưu tiên phép thử đó cho mục tiêu tổng quát hóa. T3 xếp sau vì suy giảm gia tốc và jerk quan sát được. Toàn bộ kết quả dùng các fold lịch sử đã xem, với phạm vi thăm dò. [Cách chạy tiếp](REPRODUCE.md)
'''
    (OUT/'REPORT_VI.md').write_text(body, encoding='utf8')


if __name__ == '__main__':
    main()
