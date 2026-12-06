# DiaGraMo · Kiểm chứng preprocessing Temporal và thông tin nguồn

Phân tích thăm dò trên 258 người, với sáu outer fold cố định seed 42. Đã có **12/12** fold ưu tiên hoàn tất, gồm T1 6/6 và T2 6/6. T0 tái sử dụng OOF lịch sử. [Báo cáo trước](REPORT_PHASE1_VI.md) · [Trạng thái](RUN_STATUS.json)

## 1. Preprocessing có cải thiện Temporal sau huấn luyện lại không?

Cả hai biến thể có đủ sáu fold. Các chênh lệch ghép cặp và CI 95% nằm dưới đây. T1 chênh -0,84 điểm phần trăm so với T0 trên cùng 258 người. CI chứa 0. T2 chênh 1,89 điểm phần trăm so với T0 trên cùng 258 người. CI chứa 0.

| Mô hình | Fold | n OOF | Accuracy | Macro-F1 | ROC-AUC | Balanced accuracy |
| --- | --- | --- | --- | --- | --- | --- |
| T0 | 6/6 | 258 | 71,32 | 71,32 | 80,75 | 72,17 |
| T1 | 6/6 | 258 | 70,54 | 70,48 | 77,70 | 70,87 |
| T2 | 6/6 | 258 | 73,26 | 73,21 | 78,64 | 73,66 |

| So sánh | Fold | n | F1 đối chứng | Δ điểm % | CI 95% |
| --- | --- | --- | --- | --- | --- |
| T1 − T0 | 6/6 | 258 | 71,32 | -0,84 | [-6,30 đến 4,60] |
| T2 − T0 | 6/6 | 258 | 71,32 | 1,89 | [-3,43 đến 7,02] |
| T2 − T1 | 6/6 | 258 | 70,48 | 2,73 | [-2,26 đến 7,77] |

Các tỷ lệ trong bảng là %. Các dòng có dưới sáu fold chỉ dùng những người Test đã có dự đoán. CI percentile dùng 5.000 lần lấy mẫu ghép theo người trong từng fold × nhãn và điều kiện trên các model đã fit. Khởi tạo, kiến trúc, AdamW, batch và 28 epoch theo cấu hình khóa. Chuẩn hóa học từ Train trên moment tính trước khi lưu cache float16. Test được dùng để tính metric sau epoch 28. [Audit giao thức](PHASE2_PROTOCOL_AUDIT.csv) · [Từng fold](RETRAINED_FOLD_METRICS.csv) · [So sánh ghép](RETRAINED_PAIRED_COMPARISON.csv) · [Biểu đồ F1](figures/retrained_temporal_macro_f1.svg) · [Biểu đồ CI](figures/retrained_temporal_paired_ci.svg)

| Biến thể | Fold | Trạng thái | Epoch hoàn tất | Bước optimizer |
| --- | --- | --- | --- | --- |
| T1 | 0 | completed | 28 | 756 |
| T1 | 1 | completed | 28 | 756 |
| T1 | 2 | completed | 28 | 756 |
| T1 | 3 | completed | 28 | 756 |
| T1 | 4 | completed | 28 | 756 |
| T1 | 5 | completed | 28 | 756 |
| T2 | 0 | completed | 28 | 756 |
| T2 | 1 | completed | 28 | 756 |
| T2 | 2 | completed | 28 | 756 |
| T2 | 3 | completed | 28 | 756 |
| T2 | 4 | completed | 28 | 756 |
| T2 | 5 | completed | 28 | 756 |

## 2. Biểu diễn có giữ thông tin vận động không?

T2 đổi số mẫu ở 3612/3612 recording và 114261/117284 stroke hợp lệ. T2 giữ 99,90% độ dài quỹ đạo, 98,69% velocity RMS và 78,73% acceleration RMS. T3 giữ 99,74% độ dài quỹ đạo với 44,97% acceleration RMS và 26,05% jerk RMS. Đổi riêng công thức đạo hàm từ T0 sang T1 cho tỷ số RMS gia tốc T0/T1 là 100,86%. Do mức suy giảm ở bậc cao, T3 được giữ ở phạm vi phân tích tín hiệu trong đợt này. Tỷ lệ Δt tiếp xúc trong khoảng 4,5–5,5 ms tăng từ 66,15% lên 99,76%. Thời lượng, đầu–cuối segment và chuyển trạng thái bút khớp trên toàn cohort.

| Biến thể so T1 | Đại lượng | Stroke có cặp | Stroke thay đổi | Tỷ số trung vị giữa người (%) |
| --- | --- | --- | --- | --- |
| T2 | acceleration_rms | 115267 | 111866 | 78,73 |
| T2 | duration | 117284 | 0 | 100,00 |
| T2 | jerk_rms | 114592 | 111825 | 75,43 |
| T2 | path_length | 117284 | 110224 | 99,90 |
| T2 | pressure_hf_rms | 80878 | 80878 | 94,39 |
| T2 | pressure_sd | 117284 | 115091 | 100,48 |
| T2 | samples | 117284 | 114261 | 106,85 |
| T2 | velocity_rms | 115904 | 111854 | 98,69 |
| T2 | xy_hf_rms | 80878 | 80876 | 89,33 |
| T3 | acceleration_rms | 115320 | 111892 | 44,97 |
| T3 | duration | 117284 | 0 | 100,00 |
| T3 | jerk_rms | 114624 | 111828 | 26,05 |
| T3 | path_length | 117284 | 110671 | 99,74 |
| T3 | pressure_hf_rms | 80878 | 80878 | 77,62 |
| T3 | pressure_sd | 117284 | 115290 | 100,22 |
| T3 | samples | 117284 | 0 | 100,00 |
| T3 | velocity_rms | 115904 | 111892 | 98,05 |
| T3 | xy_hf_rms | 80878 | 80876 | 63,81 |
| raw_T0_formula | acceleration_rms | 115320 | 111750 | 100,86 |
| raw_T0_formula | duration | 117284 | 0 | 100,00 |
| raw_T0_formula | jerk_rms | 114624 | 111700 | 100,73 |
| raw_T0_formula | path_length | 117284 | 0 | 100,00 |
| raw_T0_formula | pressure_hf_rms | 80878 | 0 | 100,00 |
| raw_T0_formula | pressure_sd | 117284 | 0 | 100,00 |
| raw_T0_formula | samples | 117284 | 0 | 100,00 |
| raw_T0_formula | velocity_rms | 115904 | 0 | 100,00 |
| raw_T0_formula | xy_hf_rms | 80878 | 0 | 100,00 |

Stroke được ghép theo đầu–cuối và trạng thái pen-down của segment hợp lệ T1. `raw_T0_formula` dùng cùng mẫu và cùng segment với T1 để cô lập công thức gia tốc. T2 thay lưới 5 ms, còn T3 áp dụng smoothing trên lưới T1. RMS phổ dùng lưới phân tích chung 400 mẫu mỗi đơn vị giây nguồn, detrend tuyến tính và cửa sổ Hann trong dải 20–80 chu kỳ mỗi giây nguồn. Phổ chỉ tính trên stroke dài ít nhất 0,32 giây có ít nhất 33 mẫu. Tỷ số lấy trung vị stroke trong từng người rồi lấy trung vị giữa người. Phân tích tần số còn chịu ảnh hưởng nội suy và thiếu chuẩn độc lập về chuyển động thật. Biểu đồ recording tạo cục bộ dùng ba tác vụ khóa trước, chọn recording có số mẫu trung vị theo task, chọn stroke tiếp xúc dài nhất và hiển thị tối đa giây đầu. [MOTION_FIDELITY.csv](MOTION_FIDELITY.csv) · [RESAMPLING_VALIDATION.csv](RESAMPLING_VALIDATION.csv) · [RESAMPLING_DT_DISTRIBUTION.csv](RESAMPLING_DT_DISTRIBUTION.csv) · [figures/synthetic_signal.svg](figures/synthetic_signal.svg)

## 3. Embedding có thông tin liên quan nguồn không?

| Đích | Group | Đầu vào | n | Lớp | Test thiếu lớp Train | Acc. | Macro-F1 | Bal. acc. | F1 đa số | 95% F1 hoán vị | Tỷ lệ đuôi trên |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| id_city | all | quality | 258 | 15 | 0.0 | 44,57 | 9,81 | 10,08 | 4,28 | [6,22 đến 11,22] | 0.18 |
| id_city | 1 | quality | 130 | 11 | 0.0 | 26,92 | 14,44 | 14,10 | 4,83 | [4,06 đến 14,26] | 0.03 |
| id_school_ppp | all | quality | 258 | 35 | 5.0 | 17,83 | 7,85 | 8,63 | 0,54 | [1,79 đến 5,30] | 0.01 |
| id_school_ppp | 0 | quality | 109 | 8 | 0.0 | 44,95 | 33,46 | 36,14 | 4,96 | [5,82 đến 18,78] | 0.01 |
| id_school_ppp | 1 | quality | 97 | 10 | 0.0 | 10,31 | 10,16 | 10,21 | 3,42 | [3,59 đến 15,38] | 0.31 |
| id_city | all | T0 | 258 | 15 | 0.0 | 49,22 | 11,65 | 11,78 | 4,28 | [6,70 đến 10,70] | 0.01 |
| id_city | 1 | T0 | 130 | 11 | 0.0 | 27,69 | 15,08 | 16,03 | 4,83 | [4,18 đến 13,88] | 0.02 |
| id_school_ppp | all | T0 | 258 | 35 | 5.0 | 19,38 | 8,82 | 9,43 | 0,54 | [2,18 đến 5,15] | 0.01 |
| id_school_ppp | 0 | T0 | 109 | 8 | 0.0 | 33,03 | 24,17 | 25,23 | 4,96 | [7,09 đến 19,53] | 0.01 |
| id_school_ppp | 1 | T0 | 97 | 10 | 0.0 | 14,43 | 12,62 | 12,79 | 3,42 | [5,05 đến 15,83] | 0.14 |
| id_city | all | T1 | 258 | 15 | 0.0 | 47,29 | 10,32 | 10,33 | 4,28 | [6,29 đến 10,65] | 0.06 |
| id_city | 1 | T1 | 130 | 11 | 0.0 | 23,85 | 11,54 | 12,70 | 4,83 | [4,65 đến 12,90] | 0.08 |
| id_school_ppp | all | T1 | 258 | 35 | 5.0 | 11,63 | 4,72 | 5,25 | 0,54 | [1,69 đến 4,78] | 0.05 |
| id_school_ppp | 0 | T1 | 109 | 8 | 0.0 | 24,77 | 16,75 | 17,19 | 4,96 | [6,17 đến 18,42] | 0.08 |
| id_school_ppp | 1 | T1 | 97 | 10 | 0.0 | 12,37 | 8,53 | 9,51 | 3,42 | [4,32 đến 15,05] | 0.57 |
| id_city | all | T2 | 258 | 15 | 0.0 | 46,51 | 11,22 | 11,05 | 4,28 | [6,33 đến 10,93] | 0.03 |
| id_city | 1 | T2 | 130 | 11 | 0.0 | 22,31 | 10,36 | 11,75 | 4,83 | [4,65 đến 12,63] | 0.14 |
| id_school_ppp | all | T2 | 258 | 35 | 5.0 | 11,63 | 5,52 | 5,95 | 0,54 | [1,77 đến 5,21] | 0.02 |
| id_school_ppp | 0 | T2 | 109 | 8 | 0.0 | 22,02 | 12,89 | 13,84 | 4,96 | [6,86 đến 18,08] | 0.35 |
| id_school_ppp | 1 | T2 | 97 | 10 | 0.0 | 13,40 | 12,44 | 12,93 | 3,42 | [4,18 đến 14,70] | 0.12 |

Các chênh lệch dưới đây là điểm phần trăm trên cùng người, cùng đích nguồn và cùng hỗ trợ lớp. [So sánh với T0](SOURCE_PROBE_EMBEDDING_DELTAS.csv)

| Embedding so với T0 | Đích | Group | n | Δ Accuracy | Δ Macro-F1 | Δ Balanced accuracy |
| --- | --- | --- | --- | --- | --- | --- |
| T1 | id_city | all | 258 | -1,94 | -1,33 | -1,45 |
| T1 | id_city | 1 | 130 | -3,85 | -3,54 | -3,33 |
| T1 | id_school_ppp | all | 258 | -7,75 | -4,10 | -4,18 |
| T1 | id_school_ppp | 0 | 109 | -8,26 | -7,41 | -8,03 |
| T1 | id_school_ppp | 1 | 97 | -2,06 | -4,09 | -3,27 |
| T2 | id_city | all | 258 | -2,71 | -0,43 | -0,72 |
| T2 | id_city | 1 | 130 | -5,38 | -4,72 | -4,28 |
| T2 | id_school_ppp | all | 258 | -7,75 | -3,30 | -3,48 |
| T2 | id_school_ppp | 0 | 109 | -11,01 | -11,28 | -11,39 |
| T2 | id_school_ppp | 1 | 97 | -1,03 | -0,17 | 0,14 |

Group 0 chỉ có City 1, nên city thiếu hỗ trợ để đánh giá. Trong mỗi group, probe giữ nguồn có ít nhất sáu người và thống kê nguồn hiếm/thiếu trong Train riêng. Cùng người và nhãn nguồn được dùng cho quality và từng embedding đủ sáu encoder. Mỗi encoder đọc cache đúng fold, checkpoint có hash và danh sách Train/Test khớp. Probe fit imputer, scaler và logistic trên Train. Đối chứng hoán vị xáo thứ tự hàng đặc trưng trong từng fold × group, giữ nguyên nhãn và biên Train/Test, rồi fit lại probe trong 99 lần. Các khoảng là phân bố đối chứng có điều kiện trên cohort và encoder đã fit. [SOURCE_PROBE_VALIDATION.csv](SOURCE_PROBE_VALIDATION.csv) · [SOURCE_PROBE_CONFUSION.csv](SOURCE_PROBE_CONFUSION.csv) · [SOURCE_PROBE_SUPPORT.csv](SOURCE_PROBE_SUPPORT.csv) · [Biểu đồ source probe](figures/source_probe_validation.svg)

## 4. Dấu hiệu nguồn có ảnh hưởng đến dự đoán group không?

| Can thiệp trên T0 | n | Đổi nhãn | Sửa đúng | Đổi sang sai | Δ accuracy (điểm %) |
| --- | --- | --- | --- | --- | --- |
| T4_scale | 258 | 109 | 33 | 76 | -16,67 |
| T4_clock | 258 | 108 | 23 | 85 | -24,03 |
| T4_motion | 258 | 58 | 32 | 26 | 2,33 |
| T4_metadata | 258 | 3 | 2 | 1 | 0,39 |

Với can thiệp pressure/scale, hai city có cỡ mẫu lớn nhất có tỷ lệ đổi quyết định city1 33/122 (27,05%) và city4 29/47 (61,70%). Tỷ lệ theo city còn phản ánh khác biệt thành phần nhãn.

Đối chiếu T4 dùng dự đoán ngoài fold của T0 đóng băng trên đúng người. T4 scale bỏ pressure và chuẩn hóa bán kính tọa độ trước khi dựng đạo hàm và tâm segment. T4 clock thay clock vật lý, đạo hàm theo thời gian, cờ clock, biên do clock và metadata quan hệ. Những can thiệp này cũng đổi tín hiệu mang thông tin vận động. Kết quả định lượng độ nhạy của quyết định khi thay đầu vào. Cơ chế mô hình khai thác nguồn vẫn chưa xác định. Bảng theo từng nguồn và nhãn dùng ngưỡng mô tả tối thiểu sáu người. [Bảng theo nguồn và nhãn](GROUP_DECISION_SENSITIVITY.csv)

## 5. Tổng hợp bằng chứng về nguồn thu thập

**Liên hệ nguồn–nhãn.** Cramér V là 0.947 theo city và 0.957 theo site. Chỉ 1/15 city và 4/35 site có cả hai nhãn. Điểm OOF trên cohort này chưa tách được đóng góp của tín hiệu gắn với group và bối cảnh thu thập. [Đối chiếu nhãn theo nguồn](../data_audit_v3/source_label_contingency.csv)

**Khả năng đọc thông tin nguồn.** Trên 109 người group 0 tại City 1, Macro-F1 dự đoán site là đặc trưng chất lượng 33,46% (cận trên đối chứng 18,78%), T0 24,17% (cận trên đối chứng 19,53%), T1 16,75% (cận trên đối chứng 18,42%), T2 12,89% (cận trên đối chứng 18,08%). Nhãn group và city giống nhau trong phạm vi này. So sánh đo khả năng của probe tuyến tính trên cohort hiện có. [Source probe](SOURCE_PROBE_VALIDATION.csv)

**Độ nhạy acquisition.** Sai khác Δt trung vị giữa người biến mất khi làm tròn ở mức chẩn đoán 9 chữ số. Đây là bằng chứng về độ nhạy số học. [Kiểm tra precision](ACQUISITION_PRECISION.csv) Trên T0 đóng băng, thay clock đổi 108/258 dự đoán và có Δ accuracy -24,03 điểm % còn thay áp lực/thang tọa độ đổi 109/258 dự đoán và có Δ accuracy -16,67 điểm %. Hai can thiệp cũng làm đổi các đầu vào mang thông tin vận động. [Độ nhạy quyết định](GROUP_DECISION_SENSITIVITY.csv)

Để tách cơ chế shortcut khỏi khác biệt kỹ thuật và tuyển mẫu, cần metadata thiết bị theo phiên, phiên bản xuất, cấu hình lấy mẫu/hiệu chuẩn, giao thức ghi và cohort độc lập có đủ hai nhãn theo nguồn. Chênh lệch probe giữa T0/T1/T2 mô tả mức độ dễ đọc nguồn, còn độ nhạy T4 mô tả quyết định khi can thiệp đầu vào.

## 6. Hướng nghiên cứu tiếp theo

Giữ Kinematic (Macro-F1 OOF lịch sử 84,72%) làm mốc nội bộ và dùng Temporal cho đối chiếu T1/T2 cùng trọng số kiến trúc. Tập trung xác minh metadata và thu cohort có đủ hai nhãn trong mỗi nguồn. Ưu tiên phép thử đó cho mục tiêu tổng quát hóa. T3 xếp sau vì suy giảm gia tốc và jerk quan sát được. Toàn bộ kết quả dùng các fold lịch sử đã xem, với phạm vi thăm dò. [Cách chạy tiếp](REPRODUCE.md)
