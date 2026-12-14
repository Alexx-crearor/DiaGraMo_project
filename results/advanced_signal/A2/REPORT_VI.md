# A2 · Advanced signal processing

SVC thô được tách ở đổi trạng thái bút hoặc sai cadence; chỉ stroke contact có ít nhất chín mẫu vào mô tả. Grid dùng khoảng 5 ms; smooth áp Savitzky–Golay bậc 2 cửa sổ 7 sau grid; clock làm tròn thời gian tương đối 1 µs rồi dùng grid. Native dùng timestamp thật cho đạo hàm vận tốc và cadence trung vị làm xấp xỉ khi tính FFT hoặc fractional. Fractional Grünwald–Letnikov bậc 0,5 và 1,5 dùng tối đa 32 hệ số; DWT packet db2 tầng 3; modulation dùng phổ envelope Hilbert; spectral và ordinal entropy, Hjorth và động học cung bổ sung statistics, trajectory, energy và FFT. Gộp median/IQR theo stroke từng task. Chấm từng block riêng, cộng độc lập vào K, bỏ từng block và so sánh các biến thể preprocessing. Inner-selected giữ ngưỡng 0,5 và chọn trên pooled inner OOF. Phân tích signal fidelity dùng 24 người chọn ngẫu nhiên bằng seed 871, không dùng nhãn. Bảng báo tỷ số theo recording so với native cho thời lượng, quãng đường, RMS tốc độ, gia tốc, jerk và pressure. [Signal fidelity](Signal_fidelity.csv)

| Phương pháp | Macro-F1 | ROC-AUC | Accuracy | Δ F1, CI95% (điểm %) |
| --- | ---: | ---: | ---: | ---: |
| Historical | 84.72% | 90.69% | 84.88% | +0.00 [+0.00, +0.00] |
| Fractional | 69.17% | 75.52% | 69.77% | -15.55 [-22.28, -8.76] |
| K+Fractional | 83.18% | 90.62% | 83.33% | -1.54 [-4.69, +1.64] |
| K+all minus Fractional | 84.72% | 89.30% | 84.88% | +0.00 [-3.55, +3.52] |
| WaveletPacket | 67.08% | 73.85% | 67.83% | -17.64 [-24.00, -11.39] |
| K+WaveletPacket | 84.66% | 89.70% | 84.88% | -0.05 [-2.86, +2.73] |
| K+all minus WaveletPacket | 82.04% | 89.81% | 82.17% | -2.68 [-6.59, +1.25] |
| Modulation | 61.26% | 69.86% | 62.02% | -23.46 [-30.19, -17.06] |
| K+Modulation | 83.50% | 89.62% | 83.72% | -1.22 [-3.97, +1.48] |
| K+all minus Modulation | 84.34% | 90.10% | 84.50% | -0.38 [-4.28, +3.49] |
| SpectralEntropy | 66.47% | 70.00% | 67.44% | -18.25 [-24.28, -12.38] |
| K+SpectralEntropy | 82.77% | 89.91% | 82.95% | -1.95 [-4.28, +0.07] |
| K+all minus SpectralEntropy | 83.55% | 90.44% | 83.72% | -1.16 [-5.01, +2.44] |
| Nonlinear | 66.27% | 70.73% | 67.44% | -18.44 [-24.99, -12.29] |
| K+Nonlinear | 81.82% | 89.60% | 82.17% | -2.90 [-6.06, +0.14] |
| K+all minus Nonlinear | 84.34% | 90.62% | 84.50% | -0.38 [-3.88, +3.10] |
| TrajectoryEnergyFFT | 72.78% | 77.49% | 73.64% | -11.94 [-18.14, -5.91] |
| K+TrajectoryEnergyFFT | 83.09% | 90.47% | 83.33% | -1.63 [-4.40, +1.11] |
| K+all minus TrajectoryEnergyFFT | 82.71% | 89.64% | 82.95% | -2.00 [-5.53, +1.46] |
| K+all:native | 82.33% | 90.15% | 82.56% | -2.38 [-6.32, +1.51] |
| K+all:grid | 83.55% | 90.08% | 83.72% | -1.16 [-4.72, +2.37] |
| K+all:smooth | 82.01% | 89.90% | 82.17% | -2.70 [-6.91, +1.24] |
| K+all:clock | 85.45% | 89.91% | 85.66% | +0.73 [-3.13, +4.43] |
| Inner-selected | 82.77% | 90.13% | 82.95% | -1.95 [-5.08, +1.18] |

Chấm trên 258 người, sáu outer fold đã khóa. CI bootstrap ghép cặp theo fold × nhãn, 5.000 lần, điều kiện trên dự đoán đã fit. Các xếp hạng theo outer OOF dùng để mô tả. City/site chỉ dùng cho kiểm toán.

[Excel](A2.xlsx) · [CI](Paired_CI.csv) · [Nguồn](Source_audit.csv) · [Biểu đồ](oof.png)
