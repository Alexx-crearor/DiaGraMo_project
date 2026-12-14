# A3 · Advanced signal processing

MultiRocket và HYDRA là transformer aeon, fit lại ở từng Train, với logistic L2 chọn C trong 3 inner fold. Tensor có 128 vị trí theo tiến trình của mỗi recording và năm kênh mỗi task: x/y đã chuẩn hóa hình dạng, log tốc độ, log áp lực và pen. Các task là kênh song song theo tiến trình, không hàm ý thời gian đồng bộ. So sánh biến đổi riêng, ghép đủ 1.036 Kinematic với embedding và fusion 50:50 với Kinematic LightGBM lịch sử. K-linear là đối chứng cùng đầu logistic của early fusion. Các cấu hình kernel giữ cố định trong nghiên cứu.

| Phương pháp | Macro-F1 | ROC-AUC | Accuracy | Δ F1, CI95% (điểm %) |
| --- | ---: | ---: | ---: | ---: |
| Historical | 84.72% | 90.69% | 84.88% | +0.00 [+0.00, +0.00] |
| K-linear | 78.64% | 84.89% | 78.68% | -6.07 [-11.42, -0.92] |
| MultiRocket | 66.69% | 70.17% | 67.05% | -18.03 [-24.52, -12.01] |
| HYDRA | 62.71% | 64.02% | 63.18% | -22.01 [-29.20, -15.36] |
| K+MultiRocket | 78.97% | 83.47% | 79.07% | -5.75 [-11.05, -0.74] |
| K+HYDRA | 79.06% | 86.47% | 79.07% | -5.66 [-10.75, -0.64] |
| K+MultiRocket+HYDRA | 76.28% | 82.65% | 76.36% | -8.44 [-14.03, -3.05] |
| Fixed50 K+MultiRocket | 79.53% | 88.00% | 79.84% | -5.19 [-9.20, -1.33] |
| Fixed50 K+HYDRA | 83.47% | 89.62% | 83.72% | -1.25 [-4.06, +1.53] |

Chấm trên 258 người, sáu outer fold đã khóa. CI bootstrap ghép cặp theo fold × nhãn, 5.000 lần, điều kiện trên dự đoán đã fit. Các xếp hạng theo outer OOF dùng để mô tả. City/site chỉ dùng cho kiểm toán.

[Excel](A3.xlsx) · [CI](Paired_CI.csv) · [Nguồn](Source_audit.csv) · [Biểu đồ](oof.png)
