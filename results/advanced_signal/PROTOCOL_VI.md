# DiaGraMo · Advanced signal processing

Nhánh xuất phát từ `634f6d1`. Giữ 258 người, 14 task, nhãn `group`, sáu outer fold, 3 inner fold và ngưỡng 0,5. Kinematic LightGBM lịch sử đạt Macro-F1 84,72%. Mức 90% là mốc đối chiếu. Outer Test được giữ ngoài việc fit transform, chọn cấu hình, early stopping và chọn ngưỡng.

| Phần | Phép đối chiếu |
| --- | --- |
| A1 | Tuning LightGBM, XGBoost và CatBoost với 100 trial mỗi họ mỗi outer fold |
| A2 | Fractional, wavelet packet, modulation, entropy, nonlinear và trajectory/energy/FFT. Chấm từng block, cộng vào K, drop-one và audit xử lý timestamp |
| A3 | MultiRocket và HYDRA riêng, ghép K và fixed 50:50 với baseline |
| A4 | Outer-Test TreeSHAP, grouped ablation và permutation có điều kiện theo city/site |

Giữ dữ liệu thô và checkpoint cũ. Cache participant mới nằm trong `data/derived/advanced_signal/raw_cache/`. OOF theo người, TreeSHAP theo người, trạng thái Optuna và log giữ local. Các bảng xuất lên nhánh chỉ có kết quả tổng hợp. Các fold đã được nghiên cứu trước và có overlap nguồn hạn chế. Khoảng bootstrap ghép cặp không bao gồm bất định do tái tuyển mẫu hoặc refit.

## Tái lập

Dùng `.venv` và các dependencies local của HiMEX-DG và Kinematic Engineering. Aeon 1.1.0 được dùng để tương thích với môi trường Python 3.10 hiện có. Chạy từ thư mục gốc và để script tiếp tục từ checkpoint phase, fold hoặc trial.

```powershell
.venv\Scripts\python.exe -m pip install --target data/derived/advanced_signal/deps --no-deps -r scripts/advanced_signal/requirements-extra.txt
powershell -ExecutionPolicy Bypass -File scripts/advanced_signal/run.ps1
.venv\Scripts\python.exe scripts/advanced_signal/synthesis.py
```

Thêm `-Publish` để commit và push từng phần khi hoàn tất. [Early stopping LightGBM](https://lightgbm.readthedocs.io/en/stable/Python-Intro.html) · [XGBoost](https://xgboost.readthedocs.io/en/stable/python/python_api.html) · [Aeon 1.1](https://www.aeon-toolkit.org/en/v1.1.0/api_reference/auto_generated/aeon.classification.convolution_based.MultiRocketHydraClassifier.html)

Đạo hàm phân thứ hữu hạn ở đây là descriptor mới trên vận tốc từng stroke. Nghiên cứu trước dùng phân tích hướng chuyển động và fractional calculus để khảo sát vận động graphomotor. Bộ Wavelet Packet lấy các node theo thứ tự tần số. [Nghiên cứu Gavenčiak](https://www.vut.cz/en/students/final-thesis/detail/170993?zp_id=170993) · [PyWavelets](https://pywavelets.readthedocs.io/en/latest/ref/wavelet-packets.html)
