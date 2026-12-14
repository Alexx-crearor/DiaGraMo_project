# DiaGraMo · Kết quả Advanced Signal Processing

Baseline Kinematic LightGBM lịch sử đạt Macro-F1 84,72%. Quy trình chọn bằng inner CV ở A1 đạt 82.61%, ở A2 đạt 82.77%. Các dòng cao nhất theo từng phần trong bảng là mô tả trên outer OOF, với cùng 258 người và sáu fold đã được nghiên cứu trước. CI ghép cặp theo fold × nhãn mô tả biến thiên có điều kiện trên bộ dự đoán đã fit.

| Phần | Phương pháp | Macro-F1 OOF | ROC-AUC | Δ F1 và CI95% (điểm %) |
| --- | --- | ---: | ---: | ---: |
| Baseline | Kinematic LightGBM lịch sử | 84.72% | 90.69% | 0,00 |
| A1 | Inner-selected | 82.61% | 89.11% | -2.11 [-6.07, +1.82] |
| A1 | XGBoost | 83.43% | 88.95% | -1.28 [-4.94, +2.27] |
| A2 | Inner-selected | 82.77% | 90.13% | -1.95 [-5.08, +1.18] |
| A2 | K+all:clock | 85.45% | 89.91% | +0.73 [-3.13, +4.43] |
| A3 | Fixed50 K+HYDRA | 83.47% | 89.62% | -1.25 [-4.06, +1.53] |
| A4 | K+all minus Fractional | 84.72% | 89.30% | +0.00 [-3.55, +3.52] |

## Số cây và lựa chọn inner CV

Trong các thử nghiệm cố định số cây và giữ nguyên các tham số khác, điểm Macro-F1 inner trung bình cao nhất theo họ là CatBoost 150 cây (79.75%) · LightGBM 90 cây (78.34%) · XGBoost 150 cây (80.41%). Quy trình A1 chọn XGBoost (4/6), LightGBM (2/6) ở sáu fold. Cấu hình tham chiếu cùng tham gia mỗi lượt chọn.

## Fidelity và đóng góp block

Tỷ số trung vị sau xử lý so với native, trên 24 người chọn ngẫu nhiên. Tỷ số gần 1 cho một chỉ số chưa đảm bảo giữ được cấu trúc của chỉ số khác.

- clock: đường đi 1.000, gia tốc 0.953, jerk 1.023.
- grid: đường đi 1.000, gia tốc 0.953, jerk 1.023.
- smooth: đường đi 1.000, gia tốc 0.778, jerk 0.519.

Các ablation ghép cặp A4 so sánh cấu hình K + tất cả block grid khi bỏ từng block. TreeSHAP tính trên người Test trong đúng fold, với kiểm tra cộng tính logit. AUC trong nguồn và eta² trong từng nhãn mô tả liên hệ với nguồn thu thập. Đối chứng nguồn của ΔF1 dùng cấu hình cố định. Cấp thành phố có 103 người trong ô đổi được nhãn và p đuôi trên của ΔF1 là 0.600. Cấp địa điểm thu thập có 11 người trong ô đổi được nhãn và p đuôi trên của ΔF1 là 0.850. Thiếu chồng lấp nhãn giữa các địa điểm giới hạn khả năng diễn giải đóng góp của nguồn.

Trong đối chiếu drop-one, chênh lệch Macro-F1 lớn nhất khi giữ một block là WaveletPacket, +1.51 điểm % (CI95% [-1.65, +4.92]). Nhóm K:fft đứng đầu theo tổng trị tuyệt đối SHAP, một thước đo phụ thuộc số cột và tương quan. A3 ghi nhận Macro-F1 độc lập 66.69% cho MultiRocket và 62.71% cho HYDRA. Phép so sánh này dùng tensor 128 vị trí và cấu hình kernel đã khóa. Nó chưa cho biết mức điểm khi giữ nguyên thời gian vật lý hoặc dùng ngân sách convolution lớn hơn.

## Quyết định

Giữ Kinematic LightGBM làm baseline chính. Mở rộng không gian tuning và cho phép early stopping chưa tạo được lợi thế trên outer OOF. Các kết quả inner khác nhau theo họ ở vùng 90–150 cây, nên điểm đỉnh ở khoảng 95 cây trong E0 chỉ mô tả cấu hình đã khảo sát ở đó. Mức 90% Macro-F1 chưa đạt. Tín hiệu thăm dò của bộ đặc trưng dùng timestamp lượng tử hóa cần được kiểm tra lại trên cohort độc lập. Chênh lệch khi giữ Wavelet Packet và sự suy giảm jerk sau smoothing là hai kết quả có thể dùng để thiết kế phép thử tiếp theo với fidelity được đo trước khi fit.

[Tuning A1](A1/REPORT_VI.md) · [Tín hiệu A2](A2/REPORT_VI.md) · [MultiRocket và HYDRA](A3/REPORT_VI.md) · [Source-aware XAI](A4/REPORT_VI.md) · [Quy trình](PROTOCOL_VI.md)
