# Tái lập benchmark HiMEX-DG

Cần cohort, feature matrix, split, các bảng kiểm toán và môi trường `.venv` gốc. Cài gói bổ sung vào thư mục dữ liệu local. Khởi tạo các checkpoint foundation với dữ liệu giả để trình chạy tải trọng số công khai trước khi cố định checksum. Tập nghiên cứu chỉ được mở khi chạy benchmark local. [TabPFN](https://github.com/PriorLabs/TabPFN) · [TabICL](https://tabicl.readthedocs.io/en/latest/api.html)

```powershell
.venv\Scripts\python.exe -m pip install --target data/derived/himex_dg/deps --no-deps -r scripts/himex_dg/requirements-extra.txt
@'
import sys
sys.path.insert(0, 'scripts/himex_dg')
from nested import np, predict
x = np.random.default_rng(4).normal(size=(50, 48))
for name in ('TabPFN', 'TabICL'):
    print(name, predict((x[:40], x[40:]), np.arange(40) % 2, (name, 0, 48)))
'@ | .venv\Scripts\python.exe -
.venv\Scripts\python.exe scripts/himex_dg/p1.py
```

Có thể chạy `scripts/himex_dg/run_study.ps1` trên nhánh nghiên cứu để tiếp tục tuần tự từ P1. Script này commit và push sau mỗi phase. Để chạy local từng phase, gọi trực tiếp `p0.py`, `p1.py` hoặc `features_experiment.py P2`, `P3`, `P4` trong thư mục `scripts/himex_dg/` theo thứ tự. Checkpoint mỗi trial lưu cấu hình đã chấm trên inner CV. Checkpoint OOF giữ riêng xác suất và thứ tự Test cho từng fold. Thư mục `data/derived/himex_dg/` chứa các cache, checkpoint, log và OOF participant. Git lưu báo cáo và bảng tổng hợp.
