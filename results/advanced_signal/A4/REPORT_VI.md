# A4 · Advanced signal processing

TreeSHAP chính xác của LightGBM, chỉ giải thích outer Test và kiểm tra cộng tính trên logit. Kết quả theo nhóm ghi cả tổng dấu và tổng trị tuyệt đối để phân biệt triệt tiêu và độ rộng nhóm. Eta² mô tả liên hệ source của tín hiệu và SHAP trong từng nhãn, chỉ dùng nguồn có ít nhất năm người. Grouped ablation sử dụng đối chiếu drop-one đã khóa ở A2. Với 39 lượt draw theo city hoặc site, xáo nhãn trong ô nguồn × fold rồi fit lại mô hình đủ block. Δ so với K dùng draw lịch sử cùng seed và fold, báo p danh nghĩa đuôi trên. Chỉ 11 người thuộc các ô site có thể hoán vị nhãn. Bảng hoán vị nhóm dùng 20 lượt đổi cả block giữa người trong cùng nguồn và outer Test fold, với mô hình đóng băng, nên đo độ nhạy dự đoán khi cấu trúc tương quan có thể thay đổi. Khoảng phân vị trong bảng này mô tả biến thiên do phép xáo, và các thao tác không dùng nhãn Test để chọn hay fit. [Hoán vị nhóm trong nguồn](Group_source_permutation.csv)

| Phương pháp | Macro-F1 | ROC-AUC | Accuracy | Δ F1, CI95% (điểm %) |
| --- | ---: | ---: | ---: | ---: |
| Historical | 84.72% | 90.69% | 84.88% | +0.00 [+0.00, +0.00] |
| K+all:grid | 83.55% | 90.08% | 83.72% | -1.16 [-4.72, +2.37] |
| K+all minus Fractional | 84.72% | 89.30% | 84.88% | +0.00 [-3.55, +3.52] |
| K+all minus WaveletPacket | 82.04% | 89.81% | 82.17% | -2.68 [-6.59, +1.25] |
| K+all minus Modulation | 84.34% | 90.10% | 84.50% | -0.38 [-4.28, +3.49] |
| K+all minus SpectralEntropy | 83.55% | 90.44% | 83.72% | -1.16 [-5.01, +2.44] |
| K+all minus Nonlinear | 84.34% | 90.62% | 84.50% | -0.38 [-3.88, +3.10] |
| K+all minus TrajectoryEnergyFFT | 82.71% | 89.64% | 82.95% | -2.00 [-5.53, +1.46] |

Chấm trên 258 người, sáu outer fold đã khóa. CI bootstrap ghép cặp theo fold × nhãn, 5.000 lần, điều kiện trên dự đoán đã fit. Các xếp hạng theo outer OOF dùng để mô tả. City/site chỉ dùng cho kiểm toán.

[Excel](A4.xlsx) · [CI](Paired_CI.csv) · [Nguồn](Source_audit.csv) · [Biểu đồ](oof.png)
