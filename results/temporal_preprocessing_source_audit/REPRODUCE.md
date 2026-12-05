# Tái lập nghiên cứu DiaGraMo

Chạy từ thư mục gốc của kho mã trên nhánh `study/temporal-preprocessing-source-audit`. Môi trường `.venv` hiện có PyTorch CUDA và các gói khoa học của dự án. Dữ liệu SVC, manifest, cache T0, cấu hình Phase 4 Lite và các checkpoint T0 được đọc tại chỗ. Các cache mới, checkpoint tiếp tục, embeddings và OOF từng người nằm trong `data/derived/temporal_preprocessing_source_audit/`.

## Pha kiểm chứng T1/T2

```powershell
# Kiểm tra worker và tiến độ trong RUN_STATUS.json trước khi mở phiên mới.
# Resume T1 trước T2, checkpoint mỗi bước và làm mới báo cáo theo từng fold.
.\.venv\Scripts\python.exe scripts/temporal_preprocessing_source_audit/phase2.py train

# Làm mới kết quả từ các fold đã có, kể cả khi phiên GPU đang tiếp tục.
.\.venv\Scripts\python.exe scripts/temporal_preprocessing_source_audit/phase2.py outputs

# Kiểm toán theo stroke, phép hoán vị cho probe và độ nhạy dự đoán group.
.\.venv\Scripts\python.exe scripts/temporal_preprocessing_source_audit/phase2_motion.py
.\.venv\Scripts\python.exe scripts/temporal_preprocessing_source_audit/phase2_probe.py
.\.venv\Scripts\python.exe scripts/temporal_preprocessing_source_audit/phase2_group.py
```

Phiên `train` dùng một worker GPU, chờ worker hiện tại và bỏ qua fold đã có kết quả xác thực. T2 bắt đầu sau khi T1 đủ fold và kiểm tra resampling trên 3.612 recording hoàn tất. Mỗi fold được giới hạn 60 phút thực thi, giữ nguyên 28 epoch và số bước đã checkpoint. Trạng thái, hash checkpoint, các phép tính phân tầng và phạm vi kết quả nằm trong [báo cáo hiện tại](REPORT_VI.md) và [RUN_STATUS.json](RUN_STATUS.json). OOF và embedding theo người nằm trong cây `data/` cục bộ. Chi tiết các ca được sửa đúng hoặc đổi sang sai nằm trong `data/derived/temporal_preprocessing_source_audit/phase2_group_individual_changes.csv`. Các bảng kết quả chung dùng thống kê tổng hợp.

## Pha khảo sát ban đầu

Các lệnh dưới đây tái lập thử nghiệm và báo cáo pha trước. Bản chụp báo cáo pha trước nằm ở [REPORT_PHASE1_VI.md](REPORT_PHASE1_VI.md).

```powershell
# S1/S3, cache, replay T0 để tạo embeddings, kiểm tra độ nhạy đầu vào và S2.
.\.venv\Scripts\python.exe scripts/temporal_preprocessing_source_audit/run_audit.py diagnostic

# Chạy hoặc tiếp tục tất cả các fit theo thứ tự T1, T2, T3, T4.
.\.venv\Scripts\python.exe scripts/temporal_preprocessing_source_audit/run_audit.py fit

# Phiên giới hạn thời gian fit. Trạng thái lưu tại bước optimizer và dùng lại khi chạy tiếp.
.\.venv\Scripts\python.exe scripts/temporal_preprocessing_source_audit/run_audit.py fit --minutes 32

# Làm mới bảng, biểu đồ, trạng thái và báo cáo từ các artifact đã lưu.
.\.venv\Scripts\python.exe scripts/temporal_preprocessing_source_audit/run_audit.py outputs

# Kiểm thử các quy tắc timestamp, resampling, smoothing, ablation và ROC-AUC bootstrap.
.\.venv\Scripts\python.exe scripts/temporal_preprocessing_source_audit/test_study.py
```

`full` thực hiện `diagnostic` rồi `fit` trong cùng phiên. `temporal.py fit T1 --folds 0 --minutes 32` cho phép chạy một fold cụ thể. Checkpoint của một fold chứa trạng thái optimizer, thứ tự Train, con trỏ cập nhật, RNG và chữ ký code/dữ liệu. Một fit chỉ được ghi hoàn thành sau 28 epoch, tạo OOF Test và lưu embeddings theo fold. `source.py --embedding` chỉ fit probe khi đủ sáu fold cho một biến thể.

## Căn cứ định lượng

- T0, kiến trúc và ngân sách fit lấy từ [cấu hình Phase 4 Lite](../../configs/raw_temporal_v2/phase4_lite.json). Nguồn OOF T0 nằm trong `results/raw_temporal_v2/phase4_lite/fits/stroke_transformer_fold*/`. `evaluation.py` đối chiếu metric tổng hợp T0 với [Data Audit V3](../data_audit_v3/matched_model_metrics.csv). `temporal.py` kiểm SHA-256 checkpoint, danh sách Train/Test và tái lập logits Test đã lưu.
- S1 và S3 tái sử dụng [bảng chất lượng theo người](../data_audit_v3/sensor_quality_by_participant.csv) và [bảng chất lượng theo recording](../data_audit_v3/sensor_quality_by_recording.csv). Chẩn đoán độ chính xác số học dùng [bảng precision lịch sử](../data_audit_v3/acquisition_precision_sensitivity.csv). Báo cáo mô tả các biểu đồ bằng số thống kê tổng hợp.
- Kiểm tra vật lý tín hiệu dùng các mẫu SVC được đối chiếu SHA-256 với manifest lịch sử trước khi tạo cache. Biểu đồ minh họa chỉ vẽ tín hiệu tổng hợp. `MOTION_FIDELITY.csv` giữ các kết quả tổng hợp. Trong bảng, `changed_recordings` đếm khác biệt số học chính xác và có thể bao gồm chênh lệch rất nhỏ, còn `median_ratio` và IQR cung cấp độ lớn.
- `fixed_recipe` dùng 28 epoch và chuẩn hóa Train riêng cho mỗi phép biến đổi. `frozen_input_stress` vẫn dùng trọng số và chuẩn hóa T0. Các CI ghép cặp điều kiện trên OOF cùng người, ở cả hai chế độ. Các hàng `pending`, `partial` và `paused_budget` là trạng thái của phép chạy tại thời điểm cập nhật.
