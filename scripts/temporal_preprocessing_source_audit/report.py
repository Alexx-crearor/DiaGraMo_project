"""Render the Vietnamese report from the current local evidence."""
import json

import pandas as pd

from common import AUDIT, OUT
from evaluation import VARIANTS


def percent(value):
    return f'{100*value:.2f}'.replace('.', ',') if pd.notna(value) else '—'


def table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---']*len(headers)) + ' |',
                      *['| ' + ' | '.join(map(str, row)) + ' |' for row in rows]])


def main():
    results = pd.read_csv(OUT / 'EXPERIMENT_METRICS.csv')
    source = pd.read_csv(OUT / 'SOURCE_PROBE_RESULTS.csv', dtype={'group': str, 'fold': str})
    paired = pd.read_csv(OUT / 'PAIRED_COMPARISON.csv')
    status = json.loads((OUT / 'RUN_STATUS.json').read_text(encoding='utf8'))
    exact = results[results['mode'].eq('fixed_recipe')]
    frozen = results[results['mode'].eq('frozen_input_stress')]
    f1 = paired[paired.metric.eq('f1_macro') & paired.source.eq('all')]
    models = table(['Biến thể', 'Fit đúng giao thức', 'Accuracy', 'Macro-F1', 'ROC-AUC', 'Balanced accuracy'],
                   [(r.experiment, f'{r.folds}/6 (n={r.n})', percent(r.accuracy), percent(r.f1_macro),
                     percent(r.auc), percent(r.balanced_accuracy)) for r in exact.itertuples()])
    deltas = table(['Biến thể', 'Đối chứng', 'Giao thức', 'Fold', 'n', 'Δ Macro-F1 (điểm %)', 'CI 95%'],
                   [(r.experiment, r.reference, 'Fit' if r.mode == 'fixed_recipe' else 'T0 đóng băng', r.folds, r.n,
                     percent(r.delta), f'[{percent(r.low95)} đến {percent(r.high95)}]') for r in f1.itertuples()]) if len(f1) else 'Chưa có so sánh ghép cặp với T0.'
    pooled = source[source.fold.eq('pooled') & source.status.eq('completed')]
    pooled = pooled[~pooled.method.eq('train_majority')]
    probe = table(['Đích', 'Group', 'Phép thử', 'n', 'Số lớp', 'Accuracy', 'Macro-F1', 'Balanced accuracy', 'Log loss'],
                  [(r.target, r.group, f'{r.stage} {r.representation} / {r.variant}' if r.method == 'logistic' else
                    f'{r.stage} {r.representation} / prior Train', r.n, r.classes, percent(r.accuracy),
                    percent(r.f1_macro), percent(r.balanced_accuracy), f'{r.log_loss:.3f}') for r in pooled.itertuples()])
    importance = pd.read_csv(OUT / 'SOURCE_FEATURE_COEFFICIENTS.csv', dtype={'group': str})
    imp = importance[importance.group.eq('all') & importance.variant.eq('rounded_time_pruned')]
    top = []
    for target, rows in imp.groupby('target'):
        rank = rows.groupby('feature').coefficient_rms.mean().nlargest(5)
        top.append(f'- `{target}` — ' + ', '.join(f'`{k}` ({v:.2f})' for k, v in rank.items()) + '.')
    motion_path = OUT / 'MOTION_FIDELITY.csv'
    motion_evidence = 'Chưa có bảng động học đủ cohort.'
    motion_conclusion = ''
    if motion_path.is_file():
        motion = pd.read_csv(motion_path)
        if 'level' in motion:
            motion = motion[motion.level.eq('recording')]
        show = motion[motion.task.eq('all') & motion.experiment.isin(['T2', 'T3']) &
                      motion.metric.isin(['samples', 'segments', 'duration', 'pen_transitions', 'contact_path',
                                          'velocity_rms', 'acceleration_rms', 'jerk_rms'])]
        motion_evidence = table(['Biến thể', 'Đại lượng', 'Recording khác T1', 'Tỷ số trung vị', 'IQR tỷ số'],
                                [(r.experiment, r.metric, f'{r.changed_recordings}/{r.n_recordings}',
                                  f'{r.median_ratio:.4f}', f'[{r.p25_ratio:.4f}, {r.p75_ratio:.4f}]') for r in show.itertuples()])
        values = show.set_index(['experiment', 'metric']).median_ratio
        motion_conclusion = (f'T2 nội suy thêm {percent(values.loc["T2", "samples"]-1)}% số mẫu theo trung vị '
                             'và giữ quãng đường gần như nguyên vẹn. T3 giữ '
                             f'{percent(values.loc["T3", "contact_path"])}% quãng đường nhưng RMS gia tốc và jerk '
                             f'còn {percent(values.loc["T3", "acceleration_rms"])}% và '
                             f'{percent(values.loc["T3", "jerk_rms"])}% của T1.')
    log = []
    for name in VARIANTS[1:]:
        info = status['experiments'][name]
        state = [(row['fold'], row.get('epochs_completed', 0), row['status']) for row in info['fixed_recipe']
                 if row['status'] not in ('pending', 'completed')]
        for fold, epochs, code in state:
            log.append(f'`{name}` fold {fold} đã lưu {epochs}/28 epoch (`{code}`).')
    exact_count = int(exact.loc[~exact.experiment.eq('T0'), 'folds'].sum())
    frozen_count = int(frozen.folds.sum())
    progress = f'Đã hoàn thành {exact_count}/42 fit mới theo giao thức cố định và {frozen_count}/42 lượt đánh giá đầu vào trên T0 đóng băng.'
    if log:
        progress += ' ' + ' '.join(log)
    association = pd.read_csv(AUDIT / 'source_association_metrics.csv').set_index('field')
    city = association.loc['id_city']
    school = association.loc['id_school_ppp']
    fixed_done = exact[(exact.experiment != 'T0') & exact.folds.eq(6)]
    fit_conclusion = ('T1–T4 chưa có biến thể fit đủ sáu fold để ước lượng mức cải thiện toàn cohort.'
                      if fixed_done.empty else
                      'Các kết quả fit đủ sáu fold nằm ở bảng trên. Các khác biệt vẫn mang tính thăm dò.')
    partial_t1 = f1[f1.experiment.eq('T1') & f1['mode'].eq('fixed_recipe') & f1.folds.lt(6)]
    if len(partial_t1):
        row = partial_t1.iloc[0]
        fit_conclusion += (f' T1 đạt {percent(row.value)}% Macro-F1 trên {int(row.n)} người của '
                           f'{int(row.folds)}/6 fold, so với {percent(row.reference_value)}% của T0 trên cùng người. '
                           f'CI 95% của chênh lệch chạy từ {percent(row.low95)} đến {percent(row.high95)} điểm %.')
    frozen_full = f1[f1['mode'].eq('frozen_input_stress') & f1.reference.eq('T0') & f1.folds.eq(6)]
    stress_conclusion = ''
    if not frozen_full.empty:
        low = frozen_full.loc[frozen_full.delta.idxmin()]
        high = frozen_full.loc[frozen_full.delta.idxmax()]
        stress_conclusion = (f'Khi đóng băng T0, chênh Macro-F1 trải từ {percent(low.delta)} điểm % ({low.experiment}) '
                             f'đến {percent(high.delta)} điểm % ({high.experiment}) trên các biến thể đã đủ sáu fold.')
    t2_stress = frozen_full[frozen_full.experiment.eq('T2')]
    if len(t2_stress):
        row = t2_stress.iloc[0]
        stress_conclusion += (f' T2 chênh {percent(row.delta)} điểm % với CI 95% '
                             f'[{percent(row.low95)} đến {percent(row.high95)}] so với T0.')
    timestamp_path = OUT / 'TIMESTAMP_COMPARISON.csv'
    timestamp_evidence = ''
    if timestamp_path.is_file():
        comparison = pd.read_csv(timestamp_path).query('scope == "all"').set_index('metric')
        counts = comparison.loc['segments']
        old_count = f'{int(counts.t0_sum):,}'.replace(',', '.')
        new_count = f'{int(counts.t1_sum):,}'.replace(',', '.')
        timestamp_evidence = (f'Số segment của toàn cohort đổi từ {old_count} lên {new_count} '
                              'khi siết ngưỡng ngắt. Số mẫu gốc và số điểm hợp lệ để tính velocity, acceleration '
                              'giữ nguyên. [Đối chiếu timestamp](TIMESTAMP_COMPARISON.csv)')
    s2 = pooled[pooled.stage.eq('S2') & pooled.representation.eq('T0') & pooled.group.eq('all') &
                pooled.method.eq('logistic')].set_index('target')
    embedding_evidence = ''
    if {'id_city', 'id_school_ppp'} <= set(s2.index):
        embedding_evidence = (f'Embedding T0 đạt accuracy {percent(s2.loc["id_city", "accuracy"])}% với city '
                              f'và {percent(s2.loc["id_school_ppp", "accuracy"])}% với site, so với '
                              '47,29% và 10,47% của prior Train tương ứng. Với site trong `group=0`, '
                              'quality features đạt accuracy 44,95% và embedding đạt 33,03%, đều trên prior 24,77%.')
    report = f'''# DiaGraMo · Tiền xử lý Temporal và dấu hiệu liên quan nguồn thu thập

Phân tích thăm dò trên 258 người tham gia, 14 tác vụ và sáu fold cố định seed 42. T0 có Macro-F1 **71,32%** và Kinematic LightGBM có Macro-F1 **84,72%**. {progress} [Đối chiếu lịch sử](../data_audit_v3/matched_model_metrics.csv) · [Trạng thái](RUN_STATUS.json)

## 1. Preprocessing hiện tại có hạn chế gì?

T0 đọc bảy trường từ SVC gốc theo thứ tự ghi, dịch tọa độ về điểm đầu và tạo 21 kênh. Pipeline giữ mẫu trùng, Δt âm và điểm ở biên pen-up/pen-down. Nó tách đoạn tại chuyển trạng thái bút hoặc Δt ngoài `[0,0001; 1]`, đánh dấu độ hợp lệ và chỉ tính đạo hàm trên khoảng liên tục pen-down hợp lệ. Nó giữ elapsed time và thống kê theo đoạn, dùng signed-log, cache float16 và chuẩn hóa continuous channels bằng thống kê Train của từng fold. Mỗi vùng có patch tối đa 128 mẫu kèm mask. Attention còn nhận thời điểm bắt đầu, độ dài, tâm tọa độ và trạng thái bút của segment. Kinematic trích 74 đặc trưng/tác vụ trên 14 tác vụ, lọc các bước Δt không dương trước khi tính đặc trưng và dùng nội suy đều trong các đặc trưng phổ. [Preprocessing](../../src/diagramo/temporal/preprocessing.py) · [Segmentation](../../src/diagramo/temporal/segmentation.py) · [Dataset](../../src/diagramo/temporal/dataset.py) · [Transformer](../../src/diagramo/temporal_v2/multiscale.py) · [Trainer](../../scripts/raw_temporal_v2_training.py) · [Kinematic](../../src/diagramo/features.py)

T0 xem Δt tới 1 đơn vị nguồn là hợp lệ. Mật độ danh nghĩa trong đoạn viết và khoảng ngắt dài vì thế có thể cùng đi vào cấu trúc segment. Gia tốc T0 chia độ chênh của hai velocity trung bình theo khoảng Δt mới nhất, trong khi hai velocity đó nằm ở hai trung điểm liên tiếp. Cadence gần 0,005 theo trục thời gian nguồn. Bài báo gốc được hồ sơ provenance ghi nhận dùng giây, còn log hiệu chuẩn từng phiên hiện thiếu. Lưới T2 dùng 0,005 đơn vị thời gian nguồn theo quy ước giây của dữ liệu. T0 chưa có resampling theo stroke hoặc lọc nhẹ trong stroke. [Audit chất lượng](../data_audit_v3/PHASE_D_REPORT_VI.md) · [Provenance](../provenance_verification/DATASET_PROVENANCE_VERIFICATION_VI.md)

Tái sử dụng T0 từ Phase 4 Lite. Nghiên cứu v1 đã chạy `no_explicit_time`, `no_position` và `index_time` trên họ kiến trúc v1. Phase 2 đã thử `no_relative_time`, `no_relative_spatial` và `index_only` trên tập phát triển. Các số đó dùng làm bối cảnh cho T4 sáu fold. M1 lịch sử dự đoán **group** từ tám quality features và đạt Macro-F1 72,99%. S1 ở đây dự đoán **city/site**. [V1](../raw_temporal/REPORT_VI.md) · [Phase 2](../raw_temporal_v2/tables/phase2_development_comparison.csv) · [Shortcut audit](../shortcut_audit_overnight/REPORT_VI.md)

## 2. T1–T4 cải thiện Temporal được bao nhiêu?

{fit_conclusion} {stress_conclusion}

{models}

Các chỉ số là tỷ lệ %, gộp dự đoán ngoài fold với ngưỡng `p > 0,5`. Một dòng có ít hơn sáu fold chỉ mô tả người trong các fold đã hoàn thành. Quy trình fit giữ nguyên kiến trúc 25.252 tham số, AdamW, batch hiệu dụng 8, micro-batch 2, gradient clipping 1, seed 42 và 28 epoch như T0. T0 lấy trực tiếp OOF lịch sử. [Theo fold](FOLD_METRICS.csv) · [Kết quả](EXPERIMENT_METRICS.csv) · [Độ nhạy theo city](SOURCE_SENSITIVITY.csv) · [Cấu hình gốc](../../configs/raw_temporal_v2/phase4_lite.json)

Thống kê chuẩn hóa tính từ biểu diễn float32 trước khi đóng gói mẫu float16, gộp với trọng số đều giữa người thuộc Train. Lượt khởi tạo T1 dùng thống kê sau đóng gói đã dừng sau một epoch, trước đánh giá Test. Checkpoint đó được lưu riêng để truy vết. [Trạng thái](RUN_STATUS.json)

{deltas}

So sánh ghép đúng người và đúng fold. T0 là đối chứng chung, còn T1 là đối chứng trực tiếp cho T2 và T3. Bootstrap 5.000 lần theo người, lấy mẫu trong mỗi ô fold × group, khoảng percentile 2,5–97,5%. CI điều kiện trên các dự đoán đã lưu, đã qua nhiều vòng nghiên cứu trên cùng cohort, và chưa hiệu chỉnh cho nhiều đối chiếu. Phép thử T0 đóng băng thay đầu vào khi suy luận bằng đúng checkpoint và chuẩn hóa T0, nên đo độ nhạy trước dịch chuyển đầu vào. Phép thử fit từ đầu ước lượng khả năng thích nghi của cùng kiến trúc sau khi huấn luyện lại. [Bảng CI](PAIRED_COMPARISON.csv) · [Biểu đồ F1](figures/temporal_macro_f1.svg) · [Biểu đồ CI](figures/paired_confidence_intervals.svg)

T1 giữ nguyên sự kiện, thời điểm, độ dài bản ghi và thứ tự. T1 tách tại Δt dưới 0,0001 hoặc vượt 0,040 (tám cadence) với dung sai dấu phẩy động ở ngưỡng trên. Velocity và acceleration dùng hai mặt nạ hợp lệ, acceleration dùng khoảng cách hai trung điểm velocity. T2 lấy lưới trong từng đoạn pen-down, giữ cả hai đầu, giữ các mẫu pen-up và không nội suy qua đoạn đứt. X, y và pressure dùng nội suy tuyến tính, góc lấy mẫu lân cận để tránh nội suy sai qua điểm quấn góc. T3 dùng T1 làm đối chứng không smoothing, chỉ lọc nội đoạn pen-down, giữ hai đầu và lấy trung bình bằng trọng số thời gian. Với cadence đều, trọng số là `[0,25; 0,5; 0,25]`. [Ma trận biến thể](PREPROCESSING_ABLATION.csv) · [Tín hiệu tổng hợp](figures/synthetic_signal.svg)

{timestamp_evidence}

{motion_evidence}

{motion_conclusion}

Tỷ số tính theo recording rồi lấy trung vị mỗi người trên các tác vụ, sau đó báo cáo trung vị và IQR giữa người. T2 có thể đổi tập khoảng hợp lệ nên tỷ số đạo hàm của T2 còn phản ánh thay đổi lưới. T3 giữ nguyên các khoảng hợp lệ. Mẫu sin cách đều cho thấy T3 giữ 90,45% biên độ ở 20 chu kỳ/giây và 65,45% ở 40 chu kỳ/giây. Suy giảm dao động có thể là giảm nhiễu hoặc làm mất chuyển động thật. Chưa có chuẩn độc lập để gán ý nghĩa vận động cho các dải đó. [Bảng động học](MOTION_FIDELITY.csv) · [Đáp ứng tần số tổng hợp](SYNTHETIC_SMOOTHING_RESPONSE.csv)

## 3. Dữ liệu có chứa dấu hiệu liên quan nguồn thu thập không?

City và site liên hệ mạnh với group trong cohort. Cramér V là {city.cramers_v:.3f} theo city và {school.cramers_v:.3f} theo site. Chỉ {int(city.mixed_sources)}/15 city và {int(school.mixed_sources)}/35 site có cả hai group. S1 dùng logistic đa lớp cố định, điền trung vị và chuẩn hóa trên Train. Baseline dùng lớp đa số Train hoặc prior Laplace theo fold. Hai baseline cho cùng dự đoán cứng và khác log loss. S2 dùng vector 32 chiều trước classifier. Mỗi fold trích Train và Test bằng cùng encoder đóng băng. ID fit và chuẩn hóa của encoder được kiểm với fold, sau đó logistic chỉ fit trên Train. [Nguồn và nhãn](../data_audit_v3/source_label_contingency.csv) · [Bảng probe](SOURCE_PROBE_RESULTS.csv) · [Biểu đồ probe](figures/source_prediction.svg)

Trong Data Audit V3, đối chứng dự đoán group chỉ từ city đạt Macro-F1 97,27%. Điều đó định lượng liên hệ giữa hai trường metadata trong cohort. S1 và S2 kiểm tra chiều khác của bài toán, dùng đặc trưng tín hiệu để dự đoán metadata nguồn. [Đối chứng lịch sử](../data_audit_v3/metadata_shortcut_metrics.csv)

{probe}

{embedding_evidence}

Probe trong cùng group giữ các lớp nguồn có ít nhất sáu người. City trong `group=0` chỉ có một lớp và không thể đánh giá. Năm người thuộc site chưa xuất hiện trong Train ở ít nhất một fold khi đánh giá site toàn cohort. Các dòng pooled giữ tất cả Test hợp lệ kể cả site chưa thấy. Macro-F1 và balanced accuracy cho trọng số như nhau giữa các lớp có mặt trong phạm vi báo cáo. Việc giảm cỡ mẫu, mất lớp hiếm và phần Test chưa gặp làm các ước lượng theo site kém ổn định. [Chỉ số và hỗ trợ từng fold](SOURCE_PROBE_RESULTS.csv)

S1 làm tròn hai đặc trưng thời gian tới chín chữ số và thử loại các cột có range Train ≤ 10⁻⁸ theo đơn vị gốc. Thao tác này chỉ áp dụng trên bảng feature của probe. Macro-F1 có thể tăng khi accuracy hoặc log loss giảm chất lượng, đặc biệt với nhiều lớp hiếm. Hệ số dưới đây là RMS đa lớp, trung bình qua fold sau chuẩn hóa, dùng để định vị biến liên quan trong probe. Các biến tương quan có thể chia sẻ tín hiệu.

{chr(10).join(top)}

S3 mô tả cadence, timestamp trùng, khoảng ngắt, thang đo, độ phân giải quan sát của tọa độ, áp lực và góc theo city, site và tác vụ. Tổng 3.612 recording thuộc 258 người. Mức recording và task dùng mô tả, với người tham gia là đơn vị độc lập cho các so sánh tổng hợp. Sai khác lớn nhất của Δt trung vị giữa người là khoảng 8,90 × 10⁻¹⁵ đơn vị nguồn và mất đi khi làm tròn chín chữ số. Khi lấy trung vị mỗi người qua các tác vụ rồi gộp theo người, p01 và p99 của Δt dương lần lượt gần 0,005 và 0,006, còn mật độ hiệu dụng trung vị là 187,3 mẫu mỗi đơn vị nguồn. Các thống kê này mô tả cả nhịp lấy mẫu và thời gian bị ngắt. Khoảng cách nhỏ nhất giữa các giá trị quan sát chịu ảnh hưởng của cách ghi số, số mẫu và tín hiệu đầu vào. [Bảng acquisition](ACQUISITION_ANALYSIS.csv) · [Phân bố cadence](CADENCE_DISTRIBUTION.csv) · [Độ nhạy precision](ACQUISITION_PRECISION.csv) · [Phân bố acquisition](figures/acquisition_distributions.svg)

## 4. Đã giải quyết được gì, còn gì cần kiểm tra và hướng tiếp theo?

Phát hiện nguồn trong quality features hoặc embedding cho thấy có tín hiệu dự đoán được một phần trên các fold hiện có. Nguồn vật lý của tín hiệu vẫn mở giữa thiết bị hoặc phần mềm thu nhận, giao thức thu thập và khác biệt tuyển mẫu. Pressure, tọa độ và góc cũng phản ánh hành vi viết. Cần log thiết bị, phiên, người vận hành và phiên bản export cùng thiết kế thu thập có nhiều nhóm trong mỗi điều kiện để phân biệt các cơ chế này.

T4 kiểm tra các đường mã hóa cụ thể. T4 clock loại trường clock, cờ clock, phép chia theo thời gian vật lý và segmentation do clock. Chỉ số mẫu và số mẫu vẫn mang dấu vết gián tiếp của cadence. T4 motion và T4 metadata giữ clock ở các nhóm đầu vào khác để đo đóng góp của kênh đạo hàm và bias quan hệ thời gian tương ứng. T4 scale bỏ áp lực và chuẩn hóa bán kính từng tác vụ trước khi tính đạo hàm và tâm segment. Kết quả ablation thể hiện độ nhạy theo can thiệp. Mức cần để xác lập tính bất biến theo nguồn gồm dữ liệu ngoài nguồn thu thập hiện có và hỗ trợ đủ cả hai nhóm ở các nguồn được so sánh.

Chi phí lịch sử trung bình của Stroke Transformer là 23,4 phút mỗi fold trên GPU của dự án. 42 fit mới tương đương khoảng 16,4 giờ theo chi phí này, trước khi tính chênh lệch cache, số segment và chi phí probe. Chỉ city có cả hai nhãn có bảy người `group=1`, nên CI của phép so sánh theo city đó có độ phân giải hạn chế. Hướng tiếp theo là hoàn tất các fit đủ fold theo thứ tự T1–T4, giữ đối chứng T1 khi đánh giá T2/T3, kiểm tra dải dao động trên cùng tác vụ và xác minh trên cohort được thu độc lập. [Chi phí lịch sử](../raw_temporal_v2/phase4_lite/empirical_runtime_forecast.csv) · [Trạng thái và phạm vi](RUN_STATUS.json) · [Cách tái lập](REPRODUCE.md)
'''
    (OUT / 'REPORT_VI.md').write_text(report, encoding='utf8')


if __name__ == '__main__':
    main()
