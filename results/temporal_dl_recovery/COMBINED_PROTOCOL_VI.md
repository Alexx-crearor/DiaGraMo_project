# DiaGraMo · Temporal Recovery kết hợp

Thay thứ tự chạy ba phase bằng một thí nghiệm nested CV duy nhất. Phase 1 đã dừng theo yêu cầu và giữ checkpoint. D5 full, Duration-aware T0 và Stroke Transformer T2 đã có đủ sáu outer fold cục bộ. Stroke Transformer T0 mới chạy hai epoch trên inner split đầu. Phương pháp kết hợp fit từ đầu với full T2, cấu trúc E5 sửa bottleneck và ba mức V3.

| Mức | Window | Hidden | CNN blocks | Stride | Token/stroke | Stroke layers | Heads | FFN | Context | Epoch tối đa ban đầu |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Small | 256 | 64 | 3 | 2 | 4 | 2 | 4 | 256 | 32 | 150 |
| Base | 512 | 128 | 6 | 2 | 8 | 4 | 4 | 512 | 64 | 200 |
| Large | 1024 | 256 | 6 | 2 | 16 | 6 | 8 | 1024 | 128 | 200 |

Dữ liệu giữ nguyên 258 người, 14 task và split 6×3. Cache chỉ bỏ padding cũ, ghép lại các phần cùng stroke và giữ toàn bộ điểm hợp lệ. Các bước CNN đa thang, dilation, residual, attention theo thứ tự trước khi gộp, relative time/space, tổng hợp theo duration và cross-task attention chạy trong cùng backbone. Gradient accumulation giữ effective batch 8. Số mẫu và cửa sổ được kiểm đếm mỗi epoch.

Pilot kiểm tra số học và bộ nhớ bằng input full từ inner Train. AMP được dùng khi kiểm tra ổn định, với FP32 làm fallback. Micro-batch và chunk chỉ điều chỉnh cách thực thi. Một lượt tối thiểu 50 epoch trước khi xét dừng do BCE inner với patience 25. Nếu loss vẫn đạt đỉnh mới gần mức tối đa, tiếp tục thêm 50 epoch từ checkpoint. Từng cặp LR theo dung lượng được kiểm tra trong ba inner folds. Chọn LR và epoch refit theo BCE inner, với một lần đánh giá outer mỗi fold. Chênh lệch giữa ba mức đo gói cấu hình, vì các mức đổi nhiều trục cùng lúc.

```powershell
.venv/Scripts/python.exe scripts/temporal_dl_recovery/capacity/capacity_data.py
.venv/Scripts/python.exe scripts/temporal_dl_recovery/capacity/check_capacity.py
powershell -ExecutionPolicy Bypass -File scripts/temporal_dl_recovery/capacity/run_combined.ps1
```

Trạng thái ở `results/temporal_dl_recovery/combined/PROGRESS.json`. Log và checkpoint ở `data/derived/temporal_dl_recovery/` và được giữ cục bộ. Scheduler commit và push bảng tổng hợp của cấu hình đã đủ sáu folds. Các score OOF dùng để báo cáo trên cohort lịch sử.
