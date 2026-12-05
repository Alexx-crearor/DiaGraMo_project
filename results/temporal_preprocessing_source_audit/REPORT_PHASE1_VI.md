# DiaGraMo · Tiền xử lý Temporal và dấu hiệu liên quan nguồn thu thập

Phân tích thăm dò trên 258 người tham gia, 14 tác vụ và sáu fold cố định seed 42. T0 có Macro-F1 **71,32%** và Kinematic LightGBM có Macro-F1 **84,72%**. Đã hoàn thành 1/42 fit mới theo giao thức cố định và 42/42 lượt đánh giá đầu vào trên T0 đóng băng. `T1` fold 1 đã lưu 12/28 epoch (`paused_budget`). [Đối chiếu lịch sử](../data_audit_v3/matched_model_metrics.csv) · [Trạng thái](RUN_STATUS.json)

## 1. Preprocessing hiện tại có hạn chế gì?

T0 đọc bảy trường từ SVC gốc theo thứ tự ghi, dịch tọa độ về điểm đầu và tạo 21 kênh. Pipeline giữ mẫu trùng, Δt âm và điểm ở biên pen-up/pen-down. Nó tách đoạn tại chuyển trạng thái bút hoặc Δt ngoài `[0,0001; 1]`, đánh dấu độ hợp lệ và chỉ tính đạo hàm trên khoảng liên tục pen-down hợp lệ. Nó giữ elapsed time và thống kê theo đoạn, dùng signed-log, cache float16 và chuẩn hóa continuous channels bằng thống kê Train của từng fold. Mỗi vùng có patch tối đa 128 mẫu kèm mask. Attention còn nhận thời điểm bắt đầu, độ dài, tâm tọa độ và trạng thái bút của segment. Kinematic trích 74 đặc trưng/tác vụ trên 14 tác vụ, lọc các bước Δt không dương trước khi tính đặc trưng và dùng nội suy đều trong các đặc trưng phổ. [Preprocessing](../../src/diagramo/temporal/preprocessing.py) · [Segmentation](../../src/diagramo/temporal/segmentation.py) · [Dataset](../../src/diagramo/temporal/dataset.py) · [Transformer](../../src/diagramo/temporal_v2/multiscale.py) · [Trainer](../../scripts/raw_temporal_v2_training.py) · [Kinematic](../../src/diagramo/features.py)

T0 xem Δt tới 1 đơn vị nguồn là hợp lệ. Mật độ danh nghĩa trong đoạn viết và khoảng ngắt dài vì thế có thể cùng đi vào cấu trúc segment. Gia tốc T0 chia độ chênh của hai velocity trung bình theo khoảng Δt mới nhất, trong khi hai velocity đó nằm ở hai trung điểm liên tiếp. Cadence gần 0,005 theo trục thời gian nguồn. Bài báo gốc được hồ sơ provenance ghi nhận dùng giây, còn log hiệu chuẩn từng phiên hiện thiếu. Lưới T2 dùng 0,005 đơn vị thời gian nguồn theo quy ước giây của dữ liệu. T0 chưa có resampling theo stroke hoặc lọc nhẹ trong stroke. [Audit chất lượng](../data_audit_v3/PHASE_D_REPORT_VI.md) · [Provenance](../provenance_verification/DATASET_PROVENANCE_VERIFICATION_VI.md)

Tái sử dụng T0 từ Phase 4 Lite. Nghiên cứu v1 đã chạy `no_explicit_time`, `no_position` và `index_time` trên họ kiến trúc v1. Phase 2 đã thử `no_relative_time`, `no_relative_spatial` và `index_only` trên tập phát triển. Các số đó dùng làm bối cảnh cho T4 sáu fold. M1 lịch sử dự đoán **group** từ tám quality features và đạt Macro-F1 72,99%. S1 ở đây dự đoán **city/site**. [V1](../raw_temporal/REPORT_VI.md) · [Phase 2](../raw_temporal_v2/tables/phase2_development_comparison.csv) · [Shortcut audit](../shortcut_audit_overnight/REPORT_VI.md)

## 2. T1–T4 cải thiện Temporal được bao nhiêu?

T1–T4 chưa có biến thể fit đủ sáu fold để ước lượng mức cải thiện toàn cohort. T1 đạt 71,71% Macro-F1 trên 43 người của 1/6 fold, so với 79,07% của T0 trên cùng người. CI 95% của chênh lệch chạy từ -23,95 đến 9,10 điểm %. Khi đóng băng T0, chênh Macro-F1 trải từ -30,62 điểm % (T4_clock) đến 1,61 điểm % (T4_motion) trên các biến thể đã đủ sáu fold. T2 chênh 1,55 điểm % với CI 95% [-1,16 đến 4,26] so với T0.

| Biến thể | Fit đúng giao thức | Accuracy | Macro-F1 | ROC-AUC | Balanced accuracy |
| --- | --- | --- | --- | --- | --- |
| T0 | 6/6 (n=258) | 71,32 | 71,32 | 80,75 | 72,17 |
| T1 | 1/6 (n=43) | 72,09 | 71,71 | 80,00 | 73,26 |
| T2 | 0/6 (n=0) | — | — | — | — |
| T3 | 0/6 (n=0) | — | — | — | — |
| T4_clock | 0/6 (n=0) | — | — | — | — |
| T4_motion | 0/6 (n=0) | — | — | — | — |
| T4_scale | 0/6 (n=0) | — | — | — | — |
| T4_metadata | 0/6 (n=0) | — | — | — | — |

Các chỉ số là tỷ lệ %, gộp dự đoán ngoài fold với ngưỡng `p > 0,5`. Một dòng có ít hơn sáu fold chỉ mô tả người trong các fold đã hoàn thành. Quy trình fit giữ nguyên kiến trúc 25.252 tham số, AdamW, batch hiệu dụng 8, micro-batch 2, gradient clipping 1, seed 42 và 28 epoch như T0. T0 lấy trực tiếp OOF lịch sử. [Theo fold](FOLD_METRICS.csv) · [Kết quả](EXPERIMENT_METRICS.csv) · [Độ nhạy theo city](SOURCE_SENSITIVITY.csv) · [Cấu hình gốc](../../configs/raw_temporal_v2/phase4_lite.json)

Thống kê chuẩn hóa tính từ biểu diễn float32 trước khi đóng gói mẫu float16, gộp với trọng số đều giữa người thuộc Train. Lượt khởi tạo T1 dùng thống kê sau đóng gói đã dừng sau một epoch, trước đánh giá Test. Checkpoint đó được lưu riêng để truy vết. [Trạng thái](RUN_STATUS.json)

| Biến thể | Đối chứng | Giao thức | Fold | n | Δ Macro-F1 (điểm %) | CI 95% |
| --- | --- | --- | --- | --- | --- | --- |
| T1 | T0 | Fit | 1 | 43 | -7,36 | [-23,95 đến 9,10] |
| T1 | T0 | T0 đóng băng | 6 | 258 | -0,41 | [-2,81 đến 1,97] |
| T2 | T0 | T0 đóng băng | 6 | 258 | 1,55 | [-1,16 đến 4,26] |
| T2 | T1 | T0 đóng băng | 6 | 258 | 1,96 | [-0,03 đến 4,27] |
| T3 | T0 | T0 đóng băng | 6 | 258 | -0,79 | [-3,60 đến 1,97] |
| T3 | T1 | T0 đóng băng | 6 | 258 | -0,38 | [-1,98 đến 1,22] |
| T4_clock | T0 | T0 đóng băng | 6 | 258 | -30,62 | [-37,33 đến -23,68] |
| T4_motion | T0 | T0 đóng băng | 6 | 258 | 1,61 | [-3,16 đến 6,50] |
| T4_scale | T0 | T0 đóng băng | 6 | 258 | -17,73 | [-24,09 đến -11,33] |
| T4_metadata | T0 | T0 đóng băng | 6 | 258 | 0,38 | [-0,80 đến 1,90] |

So sánh ghép đúng người và đúng fold. T0 là đối chứng chung, còn T1 là đối chứng trực tiếp cho T2 và T3. Bootstrap 5.000 lần theo người, lấy mẫu trong mỗi ô fold × group, khoảng percentile 2,5–97,5%. CI điều kiện trên các dự đoán đã lưu, đã qua nhiều vòng nghiên cứu trên cùng cohort, và chưa hiệu chỉnh cho nhiều đối chiếu. Phép thử T0 đóng băng thay đầu vào khi suy luận bằng đúng checkpoint và chuẩn hóa T0, nên đo độ nhạy trước dịch chuyển đầu vào. Phép thử fit từ đầu ước lượng khả năng thích nghi của cùng kiến trúc sau khi huấn luyện lại. [Bảng CI](PAIRED_COMPARISON.csv) · [Biểu đồ F1](figures/temporal_macro_f1.svg) · [Biểu đồ CI](figures/paired_confidence_intervals.svg)

T1 giữ nguyên sự kiện, thời điểm, độ dài bản ghi và thứ tự. T1 tách tại Δt dưới 0,0001 hoặc vượt 0,040 (tám cadence) với dung sai dấu phẩy động ở ngưỡng trên. Velocity và acceleration dùng hai mặt nạ hợp lệ, acceleration dùng khoảng cách hai trung điểm velocity. T2 lấy lưới trong từng đoạn pen-down, giữ cả hai đầu, giữ các mẫu pen-up và không nội suy qua đoạn đứt. X, y và pressure dùng nội suy tuyến tính, góc lấy mẫu lân cận để tránh nội suy sai qua điểm quấn góc. T3 dùng T1 làm đối chứng không smoothing, chỉ lọc nội đoạn pen-down, giữ hai đầu và lấy trung bình bằng trọng số thời gian. Với cadence đều, trọng số là `[0,25; 0,5; 0,25]`. [Ma trận biến thể](PREPROCESSING_ABLATION.csv) · [Tín hiệu tổng hợp](figures/synthetic_signal.svg)

Số segment của toàn cohort đổi từ 250.225 lên 291.274 khi siết ngưỡng ngắt. Số mẫu gốc và số điểm hợp lệ để tính velocity, acceleration giữ nguyên. [Đối chiếu timestamp](TIMESTAMP_COMPARISON.csv)

| Biến thể | Đại lượng | Recording khác T1 | Tỷ số trung vị | IQR tỷ số |
| --- | --- | --- | --- | --- |
| T2 | samples | 3612/3612 | 1.0664 | [1.0641, 1.0676] |
| T2 | segments | 0/3612 | 1.0000 | [1.0000, 1.0000] |
| T2 | pen_transitions | 0/3612 | 1.0000 | [1.0000, 1.0000] |
| T2 | duration | 0/3612 | 1.0000 | [1.0000, 1.0000] |
| T2 | contact_path | 3612/3612 | 0.9998 | [0.9998, 0.9998] |
| T2 | velocity_rms | 3612/3612 | 0.9905 | [0.9904, 0.9907] |
| T2 | acceleration_rms | 3612/3612 | 0.8246 | [0.8177, 0.8298] |
| T2 | jerk_rms | 3612/3612 | 0.8347 | [0.8228, 0.8431] |
| T3 | samples | 0/3612 | 1.0000 | [1.0000, 1.0000] |
| T3 | segments | 0/3612 | 1.0000 | [1.0000, 1.0000] |
| T3 | pen_transitions | 0/3612 | 1.0000 | [1.0000, 1.0000] |
| T3 | duration | 0/3612 | 1.0000 | [1.0000, 1.0000] |
| T3 | contact_path | 3612/3612 | 0.9995 | [0.9993, 0.9996] |
| T3 | velocity_rms | 3612/3612 | 0.9899 | [0.9894, 0.9902] |
| T3 | acceleration_rms | 3612/3612 | 0.4210 | [0.4086, 0.4419] |
| T3 | jerk_rms | 3612/3612 | 0.2697 | [0.2665, 0.2722] |

T2 nội suy thêm 6,64% số mẫu theo trung vị và giữ quãng đường gần như nguyên vẹn. T3 giữ 99,95% quãng đường nhưng RMS gia tốc và jerk còn 42,10% và 26,97% của T1.

Tỷ số tính theo recording rồi lấy trung vị mỗi người trên các tác vụ, sau đó báo cáo trung vị và IQR giữa người. T2 có thể đổi tập khoảng hợp lệ nên tỷ số đạo hàm của T2 còn phản ánh thay đổi lưới. T3 giữ nguyên các khoảng hợp lệ. Mẫu sin cách đều cho thấy T3 giữ 90,45% biên độ ở 20 chu kỳ/giây và 65,45% ở 40 chu kỳ/giây. Suy giảm dao động có thể là giảm nhiễu hoặc làm mất chuyển động thật. Chưa có chuẩn độc lập để gán ý nghĩa vận động cho các dải đó. [Bảng động học](MOTION_FIDELITY.csv) · [Đáp ứng tần số tổng hợp](SYNTHETIC_SMOOTHING_RESPONSE.csv)

## 3. Dữ liệu có chứa dấu hiệu liên quan nguồn thu thập không?

City và site liên hệ mạnh với group trong cohort. Cramér V là 0.947 theo city và 0.957 theo site. Chỉ 1/15 city và 4/35 site có cả hai group. S1 dùng logistic đa lớp cố định, điền trung vị và chuẩn hóa trên Train. Baseline dùng lớp đa số Train hoặc prior Laplace theo fold. Hai baseline cho cùng dự đoán cứng và khác log loss. S2 dùng vector 32 chiều trước classifier. Mỗi fold trích Train và Test bằng cùng encoder đóng băng. ID fit và chuẩn hóa của encoder được kiểm với fold, sau đó logistic chỉ fit trên Train. [Nguồn và nhãn](../data_audit_v3/source_label_contingency.csv) · [Bảng probe](SOURCE_PROBE_RESULTS.csv) · [Biểu đồ probe](figures/source_prediction.svg)

Trong Data Audit V3, đối chứng dự đoán group chỉ từ city đạt Macro-F1 97,27%. Điều đó định lượng liên hệ giữa hai trường metadata trong cohort. S1 và S2 kiểm tra chiều khác của bài toán, dùng đặc trưng tín hiệu để dự đoán metadata nguồn. [Đối chứng lịch sử](../data_audit_v3/metadata_shortcut_metrics.csv)

| Đích | Group | Phép thử | n | Số lớp | Accuracy | Macro-F1 | Balanced accuracy | Log loss |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| id_city | all | S1 quality / raw | 258 | 15 | 44,57 | 9,81 | 10,08 | 2.219 |
| id_city | all | S1 quality / prior Train | 258 | 15 | 47,29 | 4,28 | 6,67 | 1.932 |
| id_city | all | S1 quality / rounded_time | 258 | 15 | 42,25 | 8,58 | 8,97 | 2.268 |
| id_city | all | S1 quality / rounded_time_pruned | 258 | 15 | 42,25 | 8,58 | 8,97 | 2.268 |
| id_city | 1 | S1 quality / raw | 130 | 11 | 26,92 | 14,44 | 14,10 | 3.207 |
| id_city | 1 | S1 quality / prior Train | 130 | 11 | 36,15 | 4,83 | 9,09 | 2.186 |
| id_city | 1 | S1 quality / rounded_time | 130 | 11 | 25,38 | 11,15 | 11,66 | 3.164 |
| id_city | 1 | S1 quality / rounded_time_pruned | 130 | 11 | 25,38 | 11,15 | 11,66 | 3.164 |
| id_school_ppp | all | S1 quality / raw | 258 | 35 | 17,83 | 7,85 | 8,63 | 4.323 |
| id_school_ppp | all | S1 quality / prior Train | 258 | 35 | 10,47 | 0,54 | 2,86 | 3.359 |
| id_school_ppp | all | S1 quality / rounded_time | 258 | 35 | 16,28 | 6,62 | 7,60 | 4.296 |
| id_school_ppp | all | S1 quality / rounded_time_pruned | 258 | 35 | 16,28 | 6,62 | 7,60 | 4.296 |
| id_school_ppp | 0 | S1 quality / raw | 109 | 8 | 44,95 | 33,46 | 36,14 | 1.872 |
| id_school_ppp | 0 | S1 quality / prior Train | 109 | 8 | 24,77 | 4,96 | 12,50 | 2.016 |
| id_school_ppp | 0 | S1 quality / rounded_time | 109 | 8 | 42,20 | 33,64 | 34,80 | 1.761 |
| id_school_ppp | 0 | S1 quality / rounded_time_pruned | 109 | 8 | 42,20 | 33,64 | 34,80 | 1.761 |
| id_school_ppp | 1 | S1 quality / raw | 97 | 10 | 10,31 | 10,16 | 10,21 | 3.852 |
| id_school_ppp | 1 | S1 quality / prior Train | 97 | 10 | 20,62 | 3,42 | 10,00 | 2.309 |
| id_school_ppp | 1 | S1 quality / rounded_time | 97 | 10 | 9,28 | 9,33 | 9,10 | 3.847 |
| id_school_ppp | 1 | S1 quality / rounded_time_pruned | 97 | 10 | 8,25 | 8,37 | 8,26 | 3.815 |
| id_city | all | S2 T0 / embedding | 258 | 15 | 49,22 | 11,65 | 11,78 | 2.215 |
| id_city | all | S2 T0 / prior Train | 258 | 15 | 47,29 | 4,28 | 6,67 | 1.932 |
| id_city | 1 | S2 T0 / embedding | 130 | 11 | 27,69 | 15,08 | 16,03 | 2.942 |
| id_city | 1 | S2 T0 / prior Train | 130 | 11 | 36,15 | 4,83 | 9,09 | 2.186 |
| id_school_ppp | all | S2 T0 / embedding | 258 | 35 | 19,38 | 8,82 | 9,43 | 4.248 |
| id_school_ppp | all | S2 T0 / prior Train | 258 | 35 | 10,47 | 0,54 | 2,86 | 3.359 |
| id_school_ppp | 0 | S2 T0 / embedding | 109 | 8 | 33,03 | 24,17 | 25,23 | 2.411 |
| id_school_ppp | 0 | S2 T0 / prior Train | 109 | 8 | 24,77 | 4,96 | 12,50 | 2.016 |
| id_school_ppp | 1 | S2 T0 / embedding | 97 | 10 | 14,43 | 12,62 | 12,79 | 3.306 |
| id_school_ppp | 1 | S2 T0 / prior Train | 97 | 10 | 20,62 | 3,42 | 10,00 | 2.309 |

Embedding T0 đạt accuracy 49,22% với city và 19,38% với site, so với 47,29% và 10,47% của prior Train tương ứng. Với site trong `group=0`, quality features đạt accuracy 44,95% và embedding đạt 33,03%, đều trên prior 24,77%.

Probe trong cùng group giữ các lớp nguồn có ít nhất sáu người. City trong `group=0` chỉ có một lớp và không thể đánh giá. Năm người thuộc site chưa xuất hiện trong Train ở ít nhất một fold khi đánh giá site toàn cohort. Các dòng pooled giữ tất cả Test hợp lệ kể cả site chưa thấy. Macro-F1 và balanced accuracy cho trọng số như nhau giữa các lớp có mặt trong phạm vi báo cáo. Việc giảm cỡ mẫu, mất lớp hiếm và phần Test chưa gặp làm các ước lượng theo site kém ổn định. [Chỉ số và hỗ trợ từng fold](SOURCE_PROBE_RESULTS.csv)

S1 làm tròn hai đặc trưng thời gian tới chín chữ số và thử loại các cột có range Train ≤ 10⁻⁸ theo đơn vị gốc. Thao tác này chỉ áp dụng trên bảng feature của probe. Macro-F1 có thể tăng khi accuracy hoặc log loss giảm chất lượng, đặc biệt với nhiều lớp hiếm. Hệ số dưới đây là RMS đa lớp, trung bình qua fold sau chuẩn hóa, dùng để định vị biến liên quan trong probe. Các biến tương quan có thể chia sẻ tín hiệu.

- `id_city` — `pressure_min` (0.55), `pressure_integer_fraction` (0.54), `y_min` (0.48), `y_integer_fraction` (0.48), `tilt_std` (0.48).
- `id_school_ppp` — `pressure_min` (0.54), `pressure_integer_fraction` (0.53), `x_integer_fraction` (0.47), `tilt_std` (0.47), `y_integer_fraction` (0.47).

S3 mô tả cadence, timestamp trùng, khoảng ngắt, thang đo, độ phân giải quan sát của tọa độ, áp lực và góc theo city, site và tác vụ. Tổng 3.612 recording thuộc 258 người. Mức recording và task dùng mô tả, với người tham gia là đơn vị độc lập cho các so sánh tổng hợp. Sai khác lớn nhất của Δt trung vị giữa người là khoảng 8,90 × 10⁻¹⁵ đơn vị nguồn và mất đi khi làm tròn chín chữ số. Khi lấy trung vị mỗi người qua các tác vụ rồi gộp theo người, p01 và p99 của Δt dương lần lượt gần 0,005 và 0,006, còn mật độ hiệu dụng trung vị là 187,3 mẫu mỗi đơn vị nguồn. Các thống kê này mô tả cả nhịp lấy mẫu và thời gian bị ngắt. Khoảng cách nhỏ nhất giữa các giá trị quan sát chịu ảnh hưởng của cách ghi số, số mẫu và tín hiệu đầu vào. [Bảng acquisition](ACQUISITION_ANALYSIS.csv) · [Phân bố cadence](CADENCE_DISTRIBUTION.csv) · [Độ nhạy precision](ACQUISITION_PRECISION.csv) · [Phân bố acquisition](figures/acquisition_distributions.svg)

## 4. Đã giải quyết được gì, còn gì cần kiểm tra và hướng tiếp theo?

Phát hiện nguồn trong quality features hoặc embedding cho thấy có tín hiệu dự đoán được một phần trên các fold hiện có. Nguồn vật lý của tín hiệu vẫn mở giữa thiết bị hoặc phần mềm thu nhận, giao thức thu thập và khác biệt tuyển mẫu. Pressure, tọa độ và góc cũng phản ánh hành vi viết. Cần log thiết bị, phiên, người vận hành và phiên bản export cùng thiết kế thu thập có nhiều nhóm trong mỗi điều kiện để phân biệt các cơ chế này.

T4 kiểm tra các đường mã hóa cụ thể. T4 clock loại trường clock, cờ clock, phép chia theo thời gian vật lý và segmentation do clock. Chỉ số mẫu và số mẫu vẫn mang dấu vết gián tiếp của cadence. T4 motion và T4 metadata giữ clock ở các nhóm đầu vào khác để đo đóng góp của kênh đạo hàm và bias quan hệ thời gian tương ứng. T4 scale bỏ áp lực và chuẩn hóa bán kính từng tác vụ trước khi tính đạo hàm và tâm segment. Kết quả ablation thể hiện độ nhạy theo can thiệp. Mức cần để xác lập tính bất biến theo nguồn gồm dữ liệu ngoài nguồn thu thập hiện có và hỗ trợ đủ cả hai nhóm ở các nguồn được so sánh.

Chi phí lịch sử trung bình của Stroke Transformer là 23,4 phút mỗi fold trên GPU của dự án. 42 fit mới tương đương khoảng 16,4 giờ theo chi phí này, trước khi tính chênh lệch cache, số segment và chi phí probe. Chỉ city có cả hai nhãn có bảy người `group=1`, nên CI của phép so sánh theo city đó có độ phân giải hạn chế. Hướng tiếp theo là hoàn tất các fit đủ fold theo thứ tự T1–T4, giữ đối chứng T1 khi đánh giá T2/T3, kiểm tra dải dao động trên cùng tác vụ và xác minh trên cohort được thu độc lập. [Chi phí lịch sử](../raw_temporal_v2/phase4_lite/empirical_runtime_forecast.csv) · [Trạng thái và phạm vi](RUN_STATUS.json) · [Cách tái lập](REPRODUCE.md)
