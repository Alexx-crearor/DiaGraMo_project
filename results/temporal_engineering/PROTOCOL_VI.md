# DiaGraMo · Temporal Engineering Optimization

Nhánh bắt đầu từ `431d7a6`. Ba mốc Temporal đã đọc là `35ad420` (Raw Temporal Research V2), `5340c6a` (Temporal Preprocessing and Source Audit), và `6185344` (Motor Representation and Confounds).

Giữ cùng 258 người, sáu outer folds và ba inner folds stratified trong mỗi outer Train. City/site chỉ dùng để kiểm toán. Không chạy thêm các mô tả thủ công cho Kinematic. Mọi threshold dùng `p > 0.5`. Xếp hạng các phương pháp đã khóa trên outer OOF là mô tả trên cohort đã nghiên cứu. Các stage chọn cấu hình bằng BCE inner rồi mới chấm outer.

| Phần | Phạm vi |
| --- | --- |
| Grid/Clock | Tái fit A2 từ cache lịch sử, hoán đổi đầu vào trên cây cố định và đo crossing tại leaf |
| D1 | Phát lại T0, T2, Duration-aware đủ sáu fold. So sánh fixed LR và warmup/cosine bằng ba seed ở development |
| D2 | TPE với successive halving trên inner split cố định đầu tiên. Chọn ứng viên còn lại theo ba inner fold, refit với median epoch |
| D3 | Screen một yếu tố trên một split, so ba finalist trên đủ ba split. Đo mất thông tin bằng ridge probes. MultiRocket/HYDRA dùng cửa sổ 320 ms |
| D4 | Masked Signal Modeling, Contrastive Learning và supervised, frozen convolution, fine-tuning trên đúng phần Train |
| D5 | Audit tensor, số token và decoding vật lý. So sánh stride, token/window và token/stroke, context, chiều ẩn, heads, giữ 14 task và cross-task attention. Đối chứng đủ mọi cửa sổ T2 |

Cấu hình lịch sử T0/T2 đã dùng toàn recording, giữ nguyên để đối chiếu. Cấu hình gọn lấy cửa sổ theo task trên T2 cache. Cửa sổ 128 mẫu tương ứng khoảng 640 ms của T2 khi đủ mẫu. T2 giữ endpoint từng segment, nên các khoảng cuối có thể khác đúng 5 ms. Báo coverage và không gộp qua biên segment. Benchmark CPU nội suy trực tiếp timestamp gốc lên lưới 5 ms, giữ độ dài vật lý cho từng cửa sổ. Cửa sổ không ghép giữa các task.

D5 đọc cache T2 half-storage, dùng moment trước khi pack của người Train và clip z-score trong [-10, 10] như pipeline lịch sử. Tất cả cửa sổ ở cấu hình full được đưa qua CNN theo chunk. Chunking giới hạn bộ nhớ cho activation. So sánh coverage kiểm đếm số điểm và cửa sổ sau mỗi epoch. Probe vật lý chuyển signed-log cache về đơn vị nguồn và dùng phần thời gian, số mẫu đã quan sát trong từng cửa sổ. So sánh 4 và 8 epoch dùng hai snapshot từ cùng fit.

OOF chi tiết theo người, checkpoint, logs và cache lưu tại `data/derived/temporal_engineering/`. GitHub chứa dự đoán tổng hợp, CI bootstrap, bảng Excel, figures và giao thức. Việc fit lại với cohort khác hoặc tuyển mẫu khác nằm ngoài CI hiện tại.

## Tái lập

Môi trường hiện có là Python 3.10, PyTorch 2.7.1 CUDA 12.8, aeon 1.1.0 trong `data/derived/advanced_signal/deps`, Optuna 4.5 và cache lịch sử. Dùng không quá một GPU worker. Hai queue có thể chạy đồng thời nếu đủ RAM.

```powershell
.venv/Scripts/python.exe scripts/temporal_engineering/grid_clock.py
powershell -ExecutionPolicy Bypass -File scripts/temporal_engineering/run.ps1 -Queue GPU
powershell -ExecutionPolicy Bypass -File scripts/temporal_engineering/run.ps1 -Queue CPU
powershell -ExecutionPolicy Bypass -File scripts/temporal_engineering/run.ps1 -Queue Scaling
.venv/Scripts/python.exe scripts/temporal_engineering/synthesis.py
```

Lệnh tự dùng lại cache tương thích và checkpoint epoch. Queue Scaling chạy pilot trước khi fit. D5 giữ khóa GPU chung với queue GPU, nên chạy sau D4. D2 lưu kết quả pilot và micro-batch được chọn trong `CONFIG.json`; dùng giá trị đó để lặp lại đúng cách chia micro-batch. Thêm `-Publish` để push khi phase hoàn tất. [Optuna 4.5](https://optuna.readthedocs.io/en/v4.5.0/reference/generated/optuna.pruners.SuccessiveHalvingPruner.html) · [MultiRocket](https://link.springer.com/article/10.1007/s10618-022-00844-1) · [HYDRA](https://link.springer.com/article/10.1007/s10618-023-00939-3)
