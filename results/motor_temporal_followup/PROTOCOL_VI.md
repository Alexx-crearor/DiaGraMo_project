# DiaGraMo · Quyết định và đối chiếu Motor-aware Temporal

## Baseline trên 258 người

| Vai trò | Mô hình | Macro-F1 OOF | Nguồn |
| --- | --- | ---: | --- |
| Baseline chính | Kinematic LightGBM với 1.036 đặc trưng gốc | **84,72%** | [Kiểm toán Phase 3](../motor_representation_confounds/PERMUTATION_OBSERVED.csv) |
| Baseline chuỗi thời gian | Temporal T2 | **73,21%** | [Đối chiếu T0/T1/T2](../motor_representation_confounds/TEMPORAL_OOF_METRICS.csv) |

Motor-aware giữ cùng backbone với T2. Đối chiếu development đã cho mức tăng 2,37 điểm % Macro-F1 và 3,04 điểm % ROC-AUC trên một outer fold 43 người. Hai khoảng bootstrap ghép cặp 95% đều chứa 0. Bước tiếp theo đánh giá chính biến thể đó với ngân sách huấn luyện của T2 trên đủ sáu fold. Smoothing mạnh và tăng độ phức tạp Transformer nằm ngoài phạm vi lần chạy. [Đối chiếu thăm dò Phase 3](../motor_representation_confounds/MOTOR_OUTER_PAIRED.csv)

## Đối chiếu cùng lịch huấn luyện

- Giữ sáu split lịch sử, mỗi fold 215 Train và 43 Test. Dùng seed 42, cùng backbone, AdamW và lịch cố định 28 epoch như T2 lịch sử. Chỉ thay bốn kênh đạo hàm đã khóa ở Phase 3. Chuẩn hóa fit trên Train của đúng fold.
- Dự đoán Test sau epoch cuối. Epoch, ngưỡng 0,5 và cấu hình mô hình được khóa trước khi đọc kết quả. T2 dùng sáu checkpoint và xác suất OOF đã xác thực từ lịch sử.
- Báo cáo theo từng fold, rồi tính Macro-F1, ROC-AUC, Brier và BCE OOF trên đủ 258 người. So sánh ghép cặp với T2 dùng 5.000 mẫu bootstrap trong từng fold × nhãn, seed 42. Khoảng bootstrap mô tả biến thiên theo người với các checkpoint đã fit. Sáu fold đã được xem trong các phase trước nên kết quả vẫn thuộc phạm vi thăm dò.
- Kết quả theo người và checkpoint nằm trong `data/derived/motor_representation_confounds/fixed_oof/`. Code theo dõi tiến độ từng fold và chỉ xuất điểm OOF gộp khi đủ sáu fold. [Trạng thái](RUN_STATUS.json)

## Kết quả đối chiếu trên 258 người

| Mô hình | Macro-F1 OOF | ROC-AUC OOF | Brier |
| --- | ---: | ---: | ---: |
| T2 | 73,21% | 78,64% | 0,2226 |
| Motor-aware | 62,41% | 73,94% | 0,2785 |

Motor-aware giảm **10,80 điểm % Macro-F1** (khoảng bootstrap ghép cặp 95% từ −16,66 đến −5,17) và 4,69 điểm % ROC-AUC (từ −10,07 đến +0,63). Macro-F1 tăng ở hai fold và giảm ở bốn fold. Tại ngưỡng 0,5, sensitivity giảm từ 69,93% xuống 47,55% và specificity tăng từ 77,39% lên 81,74%. [Điểm OOF](OOF_METRICS.csv) · [Bảng từng fold](FOLD_METRICS.csv) · [Khoảng bootstrap ghép cặp](PAIRED_OOF.csv)

Giữ T2 làm baseline chuỗi thời gian. Mức tăng thăm dò trên 43 người chưa lặp lại trong phép so sánh sáu fold ở lịch cố định này. Hai phép thử dùng quy mô Train và quy tắc chọn epoch khác nhau. Kết quả định lượng hiệu năng của cấu hình motor-aware đã thử trên cohort hiện có. Vai trò riêng của biểu diễn, điều kiện tuyển mẫu và khả năng tổng quát hóa theo nguồn vẫn cần kiểm chứng.

Fold cuối tiếp tục từ bước optimizer 222 sau lỗi ghi tệp trạng thái trên Windows. Kiểm tra hoàn tất xác nhận đủ 756 bước mỗi fold và một dự đoán cho mỗi người trong 258 người.

## Dữ liệu cần bổ sung song song

Data descriptor ghi nhận 295 trẻ được tuyển qua trường tiểu học và trung tâm tư vấn giáo dục–tâm lý. Nhóm có khó khăn viết tay chủ yếu đến từ các trung tâm; một phần được tuyển qua trường với chẩn đoán do trung tâm xác nhận. Biến `group` dựa trên hồ sơ có sẵn và bao gồm ca đang trong quá trình chẩn đoán. Bảng của tác giả mô tả 276 trẻ đủ tiêu chí của bài, còn phép so sánh ở đây dùng cohort đã khóa 258 người. [Data descriptor, phần Participants và Assignment of diagnosis](https://www.nature.com/articles/s41597-026-08625-x_reference.pdf#page=3)

Trong pipeline local, 294 hồ sơ merged còn 266 người có đủ 14 task. Sau bước yêu cầu `group` nhị phân, còn 258 người. Cần số lượng theo nhóm và từng nguồn ở mỗi bước tuyển và lọc để định lượng phần thiếu hụt do tuyển ban đầu và phần phát sinh khi xây cohort phân tích. [Luồng chọn cohort local](../data_audit_v3/cohort_selection_flow.csv)

Đếm theo `group` nhị phân trong manifest local, rồi lập bảng chéo với `id_city` và `id_school_ppp`. Mỗi nguồn được tính là có overlap khi cả hai ô nhãn đều khác 0. Một người có nhãn nhị phân trong tập merged thiếu mã site, nên mẫu số của đối chiếu site ở bước đó là 279 người. [Manifest kiểm toán](../data_audit_v3/participants_inventory.csv)

| Bước | Số hồ sơ | Group 0 / Group 1 | City có hai lớp | Site có hai lớp | Người ở site có hai lớp |
| --- | ---: | ---: | ---: | ---: | ---: |
| Merged | 294 | 122 / 158 | 1/15 | 5/35 | 62 |
| Đủ 14 task | 266 | 115 / 143 | 1/15 | 4/35 | 41 |
| Cohort đã khóa | 258 | 115 / 143 | 1/15 | 4/35 | 41 |

Overlap theo city đã thấp ở bước merged. Điều kiện đủ 14 task làm mất thêm overlap ở một site. Kết quả này định vị phần thay đổi trong pipeline local, còn luồng tuyển qua trường và trung tâm cần số liệu theo nguồn từ chủ dữ liệu.

Ưu tiên thu thập ở nhiều nguồn có cả hai nhóm và giữ một tập kiểm định độc lập. Cần bảng tuyển mẫu theo site và group, tiêu chí đưa vào và loại trừ, định nghĩa nhãn và cách xử lý ca bất đồng. Để phân tích acquisition, cần thêm thiết bị, phiên bản export, thiết lập lấy mẫu và quy trình thu theo phiên. Các trường này phục vụ kiểm toán dữ liệu. Neural input trong đối chiếu trên chỉ dùng tín hiệu bút và cấu trúc task/segment. [Data Audit V3](../data_audit_v3/EXECUTIVE_SUMMARY_VI.md)

## Tái lập

Chạy từ thư mục gốc bằng môi trường đã dựng cho Phase 3. Cần cache motor đã kiểm tra đủ 258 người và artifacts T2 gốc. Lệnh `fit` tiếp tục từ optimizer checkpoint của fold đang chạy, còn `summarize` chỉ cập nhật bảng và trạng thái.

```powershell
.venv\Scripts\python.exe scripts/motor_representation_confounds/motor_oof.py fit
.venv\Scripts\python.exe scripts/motor_representation_confounds/motor_oof.py summarize
```
