# DiaGraMo · Kiểm chứng preprocessing Temporal và thông tin nguồn

Phân tích thăm dò trên 258 người, với sáu outer fold cố định seed 42. Đã có **2/12** fold ưu tiên hoàn tất, gồm T1 2/6 và T2 0/6. T0 tái sử dụng OOF lịch sử. [Báo cáo trước](REPORT_PHASE1_VI.md) · [Trạng thái](RUN_STATUS.json)

## 1. Preprocessing có cải thiện Temporal sau huấn luyện lại không?

Mức thay đổi Macro-F1 trên toàn cohort còn chờ dự đoán đủ sáu fold cho T1, T2.

| Mô hình | Fold | n OOF | Accuracy | Macro-F1 | ROC-AUC | Balanced accuracy |
| --- | --- | --- | --- | --- | --- | --- |
| T0 | 6/6 | 258 | 71,32 | 71,32 | 80,75 | 72,17 |
| T1 | 2/6 | 86 | 75,58 | 75,42 | 82,05 | 75,48 |
| T2 | 0/6 | 0 | — | — | — | — |

| So sánh | Fold | n | F1 đối chứng | Δ điểm % | CI 95% |
| --- | --- | --- | --- | --- | --- |
| T1 − T0 | 2/6 | 86 | 78,89 | -3,47 | [-12,77 đến 5,75] |

Các tỷ lệ trong bảng là %. Các dòng có dưới sáu fold chỉ dùng những người Test đã có dự đoán. CI percentile dùng 5.000 lần lấy mẫu ghép theo người trong từng fold × nhãn và điều kiện trên các model đã fit. Trọng số, kiến trúc, AdamW, batch và 28 epoch giữ theo cấu hình khóa. Chuẩn hóa học từ Train trên moment tính trước khi lưu cache float16. Mốc đầu phiên tái sử dụng T1 fold 0 và xác minh checkpoint fold 1 tại 12/28 epoch, bước 345. Test được dùng để tính metric sau epoch 28. [Audit giao thức](PHASE2_PROTOCOL_AUDIT.csv) · [Từng fold](RETRAINED_FOLD_METRICS.csv) · [So sánh ghép](RETRAINED_PAIRED_COMPARISON.csv) · [Biểu đồ F1](figures/retrained_temporal_macro_f1.svg) · [Biểu đồ CI](figures/retrained_temporal_paired_ci.svg)

| Biến thể | Fold | Trạng thái | Epoch hoàn tất | Bước optimizer |
| --- | --- | --- | --- | --- |
| T1 | 0 | completed | 28 | 756 |
| T1 | 1 | completed | 28 | 756 |
| T1 | 2 | training | 19 | 537 |
| T1 | 3 | pending | 0 | — |
| T1 | 4 | pending | 0 | — |
| T1 | 5 | pending | 0 | — |
| T2 | 0 | pending | 0 | — |
| T2 | 1 | pending | 0 | — |
| T2 | 2 | pending | 0 | — |
| T2 | 3 | pending | 0 | — |
| T2 | 4 | pending | 0 | — |
| T2 | 5 | pending | 0 | — |

## 2. Biểu diễn có giữ thông tin vận động không?

T2 đổi số mẫu ở 3612/3612 recording và 114261/117284 stroke hợp lệ. T2 giữ 99,90% độ dài quỹ đạo, 98,69% velocity RMS và 78,73% acceleration RMS. T3 giữ 99,74% độ dài quỹ đạo nhưng còn 26,05% jerk RMS. Đổi riêng công thức đạo hàm từ T0 sang T1 cho tỷ số RMS gia tốc T0/T1 là 100,86%. Các mức suy giảm ở bậc cao là lý do để xếp T3 sau T1 và T2. Tỷ lệ Δt tiếp xúc trong khoảng 4,5–5,5 ms tăng từ 66,15% lên 99,76%. Thời lượng, đầu–cuối segment và chuyển trạng thái bút khớp trên toàn cohort.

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

Trong group 0 tại City 1, embedding T0 có Macro-F1 24,17% và balanced accuracy 25,23%. Cận trên 95% của Macro-F1 hoán vị là 19,53%. Kết quả đo mức nhận diện site của một probe tuyến tính.

| Đích | Group | Đầu vào | n | Lớp | Test thiếu lớp Train | Acc. | Macro-F1 | Bal. acc. | F1 đa số | 95% F1 hoán vị | Tỷ lệ đuôi trên |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| id_city | all | quality | 258.0 | 15.0 | 0.0 | 44,57 | 9,81 | 10,08 | 4,28 | [6,22 đến 11,22] | 0.18 |
| id_city | 1 | quality | 130.0 | 11.0 | 0.0 | 26,92 | 14,44 | 14,10 | 4,83 | [4,06 đến 14,26] | 0.03 |
| id_school_ppp | all | quality | 258.0 | 35.0 | 5.0 | 17,83 | 7,85 | 8,63 | 0,54 | [1,79 đến 5,30] | 0.01 |
| id_school_ppp | 0 | quality | 109.0 | 8.0 | 0.0 | 44,95 | 33,46 | 36,14 | 4,96 | [5,82 đến 18,78] | 0.01 |
| id_school_ppp | 1 | quality | 97.0 | 10.0 | 0.0 | 10,31 | 10,16 | 10,21 | 3,42 | [3,59 đến 15,38] | 0.31 |
| id_city | all | T0 | 258.0 | 15.0 | 0.0 | 49,22 | 11,65 | 11,78 | 4,28 | [6,70 đến 10,70] | 0.01 |
| id_city | 1 | T0 | 130.0 | 11.0 | 0.0 | 27,69 | 15,08 | 16,03 | 4,83 | [4,18 đến 13,88] | 0.02 |
| id_school_ppp | all | T0 | 258.0 | 35.0 | 5.0 | 19,38 | 8,82 | 9,43 | 0,54 | [2,18 đến 5,15] | 0.01 |
| id_school_ppp | 0 | T0 | 109.0 | 8.0 | 0.0 | 33,03 | 24,17 | 25,23 | 4,96 | [7,09 đến 19,53] | 0.01 |
| id_school_ppp | 1 | T0 | 97.0 | 10.0 | 0.0 | 14,43 | 12,62 | 12,79 | 3,42 | [5,05 đến 15,83] | 0.14 |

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

## 5. Điều gì đã được xác minh và còn cần hỏi tác giả?

Liên hệ source–label đã được xác nhận, với Cramér V khoảng 0,947 theo city và 0,957 theo site. Dấu hiệu trong tín hiệu và embedding được đánh giá thăm dò. Cần hỏi tác giả về thiết bị và firmware theo phiên, phiên bản xuất dữ liệu, cấu hình lấy mẫu/hiệu chuẩn, giao thức ghi và tuyển mẫu phân theo site. Nguyên nhân phần cứng, cơ chế shortcut trong classifier và khả năng tổng quát hóa ngoài nguồn cần dữ liệu bổ sung. [Bảng liên hệ nguồn và nhãn](../data_audit_v3/source_label_contingency.csv)

## 6. Hướng nghiên cứu tiếp theo

Giữ Kinematic (Macro-F1 OOF lịch sử 84,72%) làm mốc nội bộ và dùng Temporal cho đối chiếu T1/T2 cùng trọng số kiến trúc. Tập trung xác minh metadata và thu cohort có đủ hai nhãn trong mỗi nguồn. Ưu tiên phép thử đó cho mục tiêu tổng quát hóa. T3 xếp sau vì suy giảm gia tốc và jerk quan sát được. Toàn bộ kết quả dùng các fold lịch sử đã xem, với phạm vi thăm dò. [Cách chạy tiếp](REPRODUCE.md)
