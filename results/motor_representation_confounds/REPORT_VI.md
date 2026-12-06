# DiaGraMo · Biểu diễn vận động và đối chứng confounding

Nghiên cứu dùng 258 người, nhãn `group` và sáu outer fold cố định. Báo cáo phân biệt dự đoán OOF, development và phép thử trên checkpoint đóng băng. [Phase trước](../temporal_preprocessing_source_audit/REPORT_VI.md) · [Kinematic LightGBM](../shortcut_audit_overnight/REPORT_VI.md) · [Data Audit V3](../data_audit_v3/EXECUTIVE_SUMMARY_VI.md)

| Phase | Trạng thái |
| --- | --- |
| A | COMPLETED |
| B | COMPLETED |
| C | COMPLETED |
| D | COMPLETED |
| E | COMPLETED |

## A. Kiểm định hoán vị điều kiện theo nguồn

Cùng feature matrix 258 × 1.036, cùng LightGBM gốc, cùng biên 215 Train/43 Test. Tái lập xác suất OOF quan sát với dung sai 10⁻¹². Với từng city hoặc site, dùng PCG64 `SeedSequence([42003, source_index, i])` để hoán vị nhãn độc lập trong từng ô nguồn × fold, giữ nguyên số người mỗi lớp trong từng ô. Mỗi lần fit lại sáu estimator và tính điểm với nhãn đã hoán vị trên Test tương ứng. Mọi hàng đặc trưng và ID giữ nguyên. Ô thuần một lớp chỉ có một cách gán. Khoảng null là phân vị 2,5–97,5% trong 99 lần lấy mẫu có hoàn lại. p đuôi trên dùng `(1 + số null ≥ observed) / 100`, báo cáo theo từng đối chiếu và chưa hiệu chỉnh nhiều phép thử. Phạm vi `mixed_sources` lọc nguồn có hai lớp. `within_source_pairs` tổng hợp AUC theo số cặp khác lớp trong mỗi nguồn.

| Nguồn | Số nguồn có hai lớp | Ô nguồn × fold hoán vị được | Người trong ô hoán vị được |
| --- | --- | --- | --- |
| id_city | 1/15 | 5 | 103 |
| id_school_ppp | 4/35 | 4 | 11 |

| Điều kiện | Phạm vi | Chỉ số | n | Quan sát (%) | Null p2,5 / p50 / p97,5 (%) | p đuôi trên |
| --- | --- | --- | --- | --- | --- | --- |
| id_city | all | f1_macro | 258 | 84,72 | 74,58 / 78,70 / 82,73 | 0.01 |
| id_city | all | auc | 258 | 90,69 | 82,74 / 86,13 / 89,37 | 0.01 |
| id_city | mixed_sources | f1_macro | 122 | 64,03 | 39,90 / 46,18 / 55,07 | 0.01 |
| id_city | mixed_sources | auc | 122 | 89,44 | 30,17 / 53,17 / 76,06 | 0.01 |
| id_city | within_source_pairs | auc | 122 | 89,44 | 30,17 / 53,17 / 76,06 | 0.01 |
| id_school_ppp | all | f1_macro | 258 | 84,72 | 79,44 / 81,48 / 83,96 | 0.02 |
| id_school_ppp | all | auc | 258 | 90,69 | 86,91 / 88,76 / 90,43 | 0.02 |
| id_school_ppp | mixed_sources | f1_macro | 41 | 87,76 | 59,19 / 68,94 / 87,76 | 0.05 |
| id_school_ppp | mixed_sources | auc | 41 | 90,34 | 50,42 / 67,23 / 83,19 | 0.02 |
| id_school_ppp | within_source_pairs | auc | 41 | 96,08 | 41,18 / 62,75 / 86,67 | 0.02 |

Đối chứng chỉ dùng xác suất theo nguồn từ Train đạt Macro-F1 97,27% theo city và 95,70% theo site. Đây là phép đối chiếu riêng với đầu vào nguồn trực tiếp trong chính cohort này.

Với site × fold, liệt kê đủ 48 cách gán nhãn khác nhau, tái sử dụng 43 bộ fit trùng từ Monte Carlo. p chính xác của Macro-F1 toàn cohort là 0.0208 và của AUC cặp trong site là 0.0208. p chính xác là tỷ lệ gán nhãn có điểm ít nhất bằng điểm quan sát.

[PERMUTATION_NULL.csv](PERMUTATION_NULL.csv) · [PERMUTATION_OBSERVED.csv](PERMUTATION_OBSERVED.csv) · [PERMUTATION_SUMMARY.csv](PERMUTATION_SUMMARY.csv) · [PERMUTATION_SITE_EXACT.csv](PERMUTATION_SITE_EXACT.csv) · [figures/source_conditioned_null.svg](figures/source_conditioned_null.svg)

## B. Hội tụ, gradient và calibration Temporal

| Mô hình | OOF F1 (%) | OOF AUC (%) | OOF Brier | ECE-10 | BCE Train / OOF | SD F1 outer fold (điểm %) |
| --- | --- | --- | --- | --- | --- | --- |
| T0 | 71,32 | 80,75 | 0.224 | 0.182 | 0.208 / 0.753 | 7,78 |
| T1 | 70,48 | 77,70 | 0.231 | 0.177 | 0.246 / 0.758 | 6,60 |
| T2 | 73,21 | 78,64 | 0.223 | 0.193 | 0.236 / 0.739 | 10,62 |

Ở ngưỡng 0,5, T1 với T0 đổi 58, sửa đúng 28, sai thêm 30, T2 với T0 đổi 53, sửa đúng 29, sai thêm 24, T2 với T1 đổi 51, sửa đúng 29, sai thêm 22. Độ lệch giữa Train và OOF cho thấy vấn đề tổng quát hóa hoặc calibration đáng nghiên cứu.

Đối chiếu Train dùng embedding và head của checkpoint đúng fold, nên là điểm in-sample. Gradient được tính lại trên head ở cuối fit trong chế độ eval. Learning curve T0 outer chỉ có BCE Train và gradient cuối update mỗi epoch. Các curve T0 development lịch sử có validation theo epoch. T1/T2 outer lưu checkpoint cuối, thiếu curve validation theo epoch. Để xem diễn biến hiện tại, chạy T2 trên split development cố định với 143 Train, 72 validation và 43 outer Test nằm ngoài lựa chọn. Chuẩn hóa fit trên 143 Train. Dev validation được dùng để chọn epoch cho C, còn outer labels chỉ tính điểm sau khi khóa lựa chọn. ECE-10 là sai lệch calibration tuyệt đối có trọng số trên 10 khoảng xác suất đều.

[TEMPORAL_FOLD_DIAGNOSTICS.csv](TEMPORAL_FOLD_DIAGNOSTICS.csv) · [TEMPORAL_FOLD_VARIABILITY.csv](TEMPORAL_FOLD_VARIABILITY.csv) · [PREDICTION_DISTRIBUTION.csv](PREDICTION_DISTRIBUTION.csv) · [OOF_DECISION_CHANGES.csv](OOF_DECISION_CHANGES.csv) · [figures/historical_learning_curves.svg](figures/historical_learning_curves.svg) · [figures/temporal_calibration.svg](figures/temporal_calibration.svg)

## C. Một biểu diễn raw + motor với backbone cố định

Motor-aware giữ cùng T2 timeline, 21 kênh và kiến trúc. Kênh 8–9 thay bằng velocity vector với median ba khoảng khi phát hiện một đỉnh cô lập, chỉ trong stroke hợp lệ. Kênh 11 dùng độ lớn acceleration từ các trung điểm thời gian, kênh 12 là curvature có dấu từ ba điểm. Giữ raw x, y, pressure, tốc độ theo từng mẫu, elapsed time, Δt, pen-up/down và masks. Không làm mượt quỹ đạo. Cấu hình chỉ có một ứng viên với 28 epoch đối xứng và chọn epoch có BCE nhỏ nhất trên inner validation. Ghi cả mốc cố định epoch 28.

Kiểm tra toàn cohort xác nhận 17/21 kênh và cấu trúc segment khớp chính xác với T2. Bộ lọc nhận 364,156 khoảng vận tốc có đỉnh cô lập trên 38,376,512 khoảng hợp lệ. Tỷ số RMS gia tốc gộp của kênh motor so với T2 là 98,16%.

| Model | Quy tắc | Epoch | Train BCE online | Val BCE | Val F1 (%) | Val AUC (%) | Gradient trước clip | Update bị clip (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| T2_reference | best_inner_BCE | 24 | 0.394 | 0.428 | 83,01 | 87,50 | 5.273 | 100,00 |
| T2_reference | fixed_28 | 28 | 0.204 | 0.435 | 85,71 | 88,44 | 4.265 | 94,44 |
| motor_raw | best_inner_BCE | 24 | 0.374 | 0.417 | 84,48 | 89,38 | 5.065 | 94,44 |
| motor_raw | fixed_28 | 28 | 0.227 | 0.510 | 78,46 | 87,50 | 3.547 | 83,33 |

| Model | n Test | Macro-F1 (%) | ROC-AUC (%) | Brier |
| --- | --- | --- | --- | --- |
| T2_reference | 43 | 74,36 | 81,96 | 0.181 |
| motor_raw | 43 | 76,73 | 85,00 | 0.167 |

Motor-aware chênh Val BCE -0.011 và trên outer fold 43 người, chênh Macro-F1 2,37 và AUC 3,04 điểm % so với T2 development. So sánh này có một split, thuộc phạm vi thăm dò và chưa ước lượng độ ổn định qua sáu fold. Khoảng bootstrap ghép cặp 95% cho ΔF1 là -4,80 đến 9,95 điểm %, và cho ΔAUC là -2,83 đến 9,78 điểm %. Lấy lại mẫu 5.000 lần trong từng lớp, seed 42. Khoảng này chỉ phản ánh biến thiên theo mẫu Test với hai checkpoint đã cố định. Cả hai khoảng chứa 0, nên mức tăng quan sát cần được kiểm chứng trên dữ liệu độc lập. Ba điểm ước lượng đều thuận lợi cho motor-aware trên split đã dùng.

[MOTOR_INPUT_FIDELITY.csv](MOTOR_INPUT_FIDELITY.csv) · [DEVELOPMENT_CURVES.csv](DEVELOPMENT_CURVES.csv) · [DEVELOPMENT_SELECTION.csv](DEVELOPMENT_SELECTION.csv) · [MOTOR_OUTER_DIAGNOSTIC.csv](MOTOR_OUTER_DIAGNOSTIC.csv) · [MOTOR_OUTER_PAIRED.csv](MOTOR_OUTER_PAIRED.csv) · [figures/matched_development.svg](figures/matched_development.svg)

## D. Acquisition robustness

Đối chiếu identity của mọi người với dự đoán đã lưu. Can thiệp từng yếu tố trước preprocessing, giữ checkpoint và chuẩn hóa Train nguyên trạng. Tịnh tiến +10/−10 đơn vị tọa độ nguồn. Tọa độ co 2% quanh điểm đầu. Thời gian affine tăng 0,5% quanh mốc đầu recording, giữ thứ tự và thời gian ngắt theo cùng tỷ lệ. Pressure co 2% quanh 0 và giữ các điểm 0. Audit ghi nhận median x-range theo recording khoảng 197 đơn vị, median Δt dương khoảng 0,005 đơn vị nguồn và áp lực trong [0, 8192]. Các biên độ nhỏ được khóa như phép thử độ nhạy. Hiệu chuẩn và biến thiên thiết bị thực vẫn cần log theo phiên. Với từng can thiệp, dựng lại toàn bộ đạo hàm, patch, mask và metadata. Bảng phân nhóm áp dụng n ≥10, với AUC/F1 hai lớp khi mỗi lớp có ít nhất năm người. Motor-aware và T2 development dùng cùng 43 người outer với checkpoint đã chọn ở C. T0/T2 lịch sử dùng đủ sáu outer fold. [Phân bố acquisition gốc](../data_audit_v3/PHASE_D_REPORT_VI.md)

| Checkpoint | Can thiệp | n | Giữ nhãn (%) | |Δp| trung bình | Δ F1 (điểm %) | Δ AUC (điểm %) |
| --- | --- | --- | --- | --- | --- | --- |
| T0 | clock | 258 | 100,00 | 0.002 | 0,00 | 0,04 |
| T0 | pressure | 258 | 99,61 | 0.000 | -0,39 | 0,02 |
| T0 | scale | 258 | 99,61 | 0.003 | -0,39 | 0,00 |
| T0 | translation | 258 | 100,00 | 0.000 | 0,00 | 0,00 |
| T2 | clock | 258 | 98,84 | 0.006 | -0,42 | 0,18 |
| T2 | pressure | 258 | 100,00 | 0.000 | 0,00 | 0,01 |
| T2 | scale | 258 | 99,61 | 0.004 | 0,38 | 0,01 |
| T2 | translation | 258 | 100,00 | 0.000 | 0,00 | 0,00 |
| T2_reference | clock | 43 | 100,00 | 0.004 | 0,00 | -0,22 |
| T2_reference | pressure | 43 | 100,00 | 0.000 | 0,00 | 0,00 |
| T2_reference | scale | 43 | 100,00 | 0.002 | 0,00 | -0,22 |
| T2_reference | translation | 43 | 100,00 | 0.000 | 0,00 | 0,00 |
| motor_raw | clock | 43 | 97,67 | 0.004 | 2,34 | 0,00 |
| motor_raw | pressure | 43 | 100,00 | 0.000 | 0,00 | 0,00 |
| motor_raw | scale | 43 | 100,00 | 0.002 | 0,00 | -0,22 |
| motor_raw | translation | 43 | 100,00 | 0.000 | 0,00 | 0,00 |

Khoảng tỷ lệ giữ nhãn rộng nhất giữa các nguồn đủ cỡ mẫu xuất hiện ở T2 với clock theo id_school_ppp, từ 88,89% (n=18) đến 100,00% (n=27). Đây là so sánh mô tả giữa các phân nhóm có thể khác nhau về cơ cấu nhãn và tín hiệu ban đầu.

| Checkpoint | Can thiệp | Thời lượng | Quãng đường | RMS tốc độ | RMS gia tốc | RMS jerk | RMS pressure |
| --- | --- | --- | --- | --- | --- | --- | --- |
| T0 | clock | 1.0050 | 1.0000 | 0.9950 | 0.9901 | 0.9851 | 1.0000 |
| T0 | pressure | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9800 |
| T0 | scale | 1.0000 | 0.9800 | 0.9800 | 0.9800 | 0.9800 | 1.0000 |
| T0 | translation | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| T2 | clock | 1.0050 | 1.0000 | 0.9949 | 0.9821 | 0.9776 | 1.0000 |
| T2 | pressure | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9800 |
| T2 | scale | 1.0000 | 0.9800 | 0.9800 | 0.9800 | 0.9800 | 1.0000 |
| T2 | translation | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| T2_reference | clock | 1.0050 | 1.0000 | 0.9950 | 0.9822 | 0.9774 | 1.0000 |
| T2_reference | pressure | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9800 |
| T2_reference | scale | 1.0000 | 0.9800 | 0.9800 | 0.9800 | 0.9800 | 1.0000 |
| T2_reference | translation | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| motor_raw | clock | 1.0050 | 1.0000 | 0.9950 | 0.9822 | 0.9774 | 1.0000 |
| motor_raw | pressure | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9800 |
| motor_raw | scale | 1.0000 | 0.9800 | 0.9800 | 0.9800 | 0.9800 | 1.0000 |
| motor_raw | translation | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

Mỗi số là trung vị giữa người của tỷ số trung vị giữa recording, so với identity của cùng người. Với clock ×1,005 và cùng khoảng đo, tỷ số kỳ vọng là 1,005 cho thời lượng, 1/1,005 cho tốc độ, 1/1,005² cho gia tốc và 1/1,005³ cho jerk. T2 và motor-aware dựng lại lưới lấy mẫu theo thời gian và kiểm tra lại biên, nên tỷ số sau preprocessing có thể lệch khỏi các hệ số lý tưởng.

[ACQUISITION_ROBUSTNESS.csv](ACQUISITION_ROBUSTNESS.csv) · [ACQUISITION_MOTION_FIDELITY.csv](ACQUISITION_MOTION_FIDELITY.csv) · [figures/acquisition_robustness.svg](figures/acquisition_robustness.svg)

## E. Quyết định nghiên cứu và giới hạn

1. **Kinematic và liên hệ nguồn–nhãn.** Mô hình chỉ dùng nguồn đạt điểm cao trong cohort này. Có ít nhất một đối chiếu vượt giới hạn null ở mức đuôi trên 0,05. id_city p=0.01 (null trung vị 78,70%), id_school_ppp p=0.02 (null trung vị 81,48%).
2. **Training Temporal.** T2 đạt Val BCE thấp nhất 0.428 tại epoch 24, so với 0.435 tại epoch 28. Train BCE online tương ứng là 0.394 và 0.204. Ở epoch 28, 94,44% update vượt ngưỡng gradient norm 1,0 trước clip. Gradient lịch sử của T1/T2 chỉ có thể khảo sát ở head cuối fit. Train loss tiếp tục giảm trong khi validation BCE tăng 0.007 so với mốc đã chọn. Validation Brier đi từ 0.137 đến 0.121 và Macro-F1 từ 83,01% đến 85,71%. Loss Train vẫn thay đổi rõ khi kết thúc lịch. Sự khác nhau giữa các chỉ số và phạm vi một split giới hạn kết luận về hội tụ và overfitting muộn. Chênh lệch Train–OOF lịch sử tập trung vấn đề vào tổng quát hóa trên các fold đã dùng.
3. **Motor-aware.** Motor-aware chênh Val BCE -0.011 và trên outer fold 43 người, chênh Macro-F1 2,37 và AUC 3,04 điểm % so với T2 development. So sánh này có một split, thuộc phạm vi thăm dò và chưa ước lượng độ ổn định qua sáu fold. Khoảng bootstrap ghép cặp 95% cho ΔF1 là -4,80 đến 9,95 điểm %, và cho ΔAUC là -2,83 đến 9,78 điểm %. Lấy lại mẫu 5.000 lần trong từng lớp, seed 42. Khoảng này chỉ phản ánh biến thiên theo mẫu Test với hai checkpoint đã cố định. Cả hai khoảng chứa 0, nên mức tăng quan sát cần được kiểm chứng trên dữ liệu độc lập. Ba điểm ước lượng đều thuận lợi cho motor-aware trên split đã dùng.
4. **Robustness.** Thay đổi xác suất trung bình lớn nhất hiện quan sát là 0.006 ở T2 với clock, trên 258 người. Tỷ lệ giữ nhãn thấp nhất là 97,67% ở motor_raw với clock. Kết quả giới hạn ở bốn biên độ đã khai báo và checkpoint đã fit.
5. **Phần chưa xác định.** Thiếu overlap giới hạn phép suy luận điều kiện. Vai trò thiết bị, cơ chế shortcut, nhân quả và tổng quát hóa độc lập theo nguồn cần cohort đa nguồn có đủ hai nhãn, metadata thu thập theo phiên và đối chứng lặp lại. Những so sánh ở C và D thuộc phạm vi thăm dò trên cohort đã được nghiên cứu trước.

Data Audit V3 ghi nhận Cramér V nguồn–nhãn là 0,947 theo city và 0,957 theo site. Source Probe lịch sử trên 109 người cùng group 0 và cùng city đạt Macro-F1 dự đoán site 33,46% từ quality features, 24,17% từ T0, 16,75% từ T1 và 12,89% từ T2. T0 và quality vượt bách phân vị 97,5 của đối chứng tương ứng trong phân tích đó. Hai can thiệp acquisition T4 lịch sử có phạm vi lớn hơn và từng làm đổi 108–109 trên 258 quyết định của T0. Ba phép đọc bổ sung nhau về độ lệch tuyển mẫu, thông tin nguồn trong embedding và độ nhạy đầu vào. [Source Probe lịch sử](../temporal_preprocessing_source_audit/SOURCE_PROBE_VALIDATION.csv) · [Acquisition T4 lịch sử](../temporal_preprocessing_source_audit/GROUP_DECISION_SENSITIVITY.csv)

## Tái lập

Chạy từ thư mục gốc với môi trường `.venv` của dự án. Cần raw SVC, split gốc, feature matrix và checkpoint/embedding của các fit lịch sử. Nếu checkout thiếu cache và checkpoint chưa theo dõi bằng Git, khôi phục chúng theo [hướng dẫn phase trước](../temporal_preprocessing_source_audit/REPRODUCE.md) trước khi chạy. Phase A và kiểm toán B lịch sử chạy bằng CPU. Development và D dùng CUDA.

```powershell
.venv\Scripts\python.exe scripts/motor_representation_confounds/run_phase3.py full
```

Lệnh trên tiếp tục từ checkpoint khi chạy lại. Chế độ `outputs` chỉ tổng hợp artifact hiện có. Checkpoint, dữ liệu resume và OOF theo người nằm trong `data/derived/motor_representation_confounds/`. Bảng trong `results/` chỉ chứa kết quả tổng hợp. [Trạng thái và lệnh chạy lại](RUN_STATUS.json)
