# P4-R · Ablation giữ nguyên baseline

Tại `42507b1`, Kinematic-only của P2–P4 chỉ được chọn 48 hoặc 128 đặc trưng và có thêm lựa chọn classifier cùng ngưỡng. Macro-F1 78,55% khi đó thuộc về quy trình đã thay đổi nhiều yếu tố. P4-R tái lập baseline 84,72% với xác suất khớp lịch sử trong dung sai 10⁻¹². Tất cả nhánh chứa K dùng đủ 1.036 cột trước pipeline lịch sử gồm median imputation, lọc phương sai bằng 0 và chuẩn hóa fit trong Train. LightGBM và ngưỡng 0,5 được giữ cố định.

K là Kinematic, G là hình học thời gian và độ dài cung, H là motor phân cấp, R là cross-task dùng tham chiếu Group 0. Các hiệu và residual được tính lại trong từng lượt fit. Residual Train dùng cross-fitting, còn validation hay Test dùng tham chiếu của Train tương ứng. City và site chỉ dùng cho audit.

Tám cấu hình cố định và ba expert riêng dùng mọi cột của các block đã định. `Select:` dùng 16, 48 hoặc 128 cột mỗi block mới theo inner CV 3 fold, với đủ K. `Inner-selected` chọn tổ hợp và số cột mỗi block từ các lựa chọn trên, gồm cả K. Chọn theo Macro-F1 inner OOF, hòa thì dùng AUC. Các fold chọn K+H (2/6), K+G+R (1/6), K+R (1/6), K (1/6), K+G+H (1/6). Kết quả từng cấu hình mô tả trên các outer fold đã xem. Kết quả `Inner-selected` đánh giá quy trình lựa chọn khóa trước khi score outer Test.

`Calibrated stack` là logistic L2 trên logits inner OOF của K và ba expert mới. Các expert outer được fit trên outer Train, logistic được fit từ các dự đoán inner OOF của chính outer Train. K giữ nguyên pipeline lịch sử. `K-Platt` chạy logistic chỉ với expert K để đo tác động của calibration. Nhãn và ngưỡng Test đứng ngoài mọi lượt fit.

| Phương pháp | Macro-F1 | Accuracy | AUC | Sensitivity | Specificity | Balanced accuracy | Δ F1 và CI95% (điểm %) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| K | 84.72% | 84.88% | 90.69% | 86.01% | 83.48% | 84.75% | +0.00 [+0.00, +0.00] |
| K+G | 83.53% | 83.72% | 89.53% | 85.31% | 81.74% | 83.53% | -1.19 [-4.41, +2.01] |
| Select:K+G | 81.86% | 82.17% | 89.83% | 86.01% | 77.39% | 81.70% | -2.86 [-6.42, +0.65] |
| K+H | 83.53% | 83.72% | 91.12% | 85.31% | 81.74% | 83.53% | -1.19 [-4.78, +2.39] |
| Select:K+H | 82.37% | 82.56% | 90.96% | 83.92% | 80.87% | 82.39% | -2.35 [-5.95, +1.16] |
| K+R | 78.74% | 79.07% | 89.53% | 82.52% | 74.78% | 78.65% | -5.97 [-9.90, -2.40] |
| Select:K+R | 81.14% | 81.40% | 89.64% | 83.92% | 78.26% | 81.09% | -3.58 [-6.88, -0.44] |
| K+G+H | 84.31% | 84.50% | 90.03% | 86.01% | 82.61% | 84.31% | -0.40 [-4.28, +3.30] |
| Select:K+G+H | 84.31% | 84.50% | 90.96% | 86.01% | 82.61% | 84.31% | -0.40 [-4.33, +3.27] |
| K+G+R | 82.71% | 82.95% | 89.00% | 85.31% | 80.00% | 82.66% | -2.00 [-5.99, +1.90] |
| Select:K+G+R | 80.73% | 81.01% | 89.98% | 83.92% | 77.39% | 80.65% | -3.99 [-7.98, -0.36] |
| K+H+R | 82.74% | 82.95% | 91.16% | 84.62% | 80.87% | 82.74% | -1.97 [-5.61, +1.61] |
| Select:K+H+R | 83.02% | 83.33% | 90.61% | 87.41% | 78.26% | 82.84% | -1.70 [-5.73, +2.22] |
| K+G+H+R | 81.58% | 81.78% | 89.57% | 83.22% | 80.00% | 81.61% | -3.14 [-7.40, +0.78] |
| Select:K+G+H+R | 82.27% | 82.56% | 90.62% | 86.01% | 78.26% | 82.14% | -2.45 [-6.25, +1.09] |
| Inner-selected | 83.12% | 83.33% | 91.06% | 85.31% | 80.87% | 83.09% | -1.60 [-4.74, +1.23] |
| Expert:G | 71.41% | 72.09% | 77.19% | 79.02% | 63.48% | 71.25% | -13.31 [-19.26, -7.33] |
| Expert:H | 75.07% | 75.58% | 83.03% | 81.12% | 68.70% | 74.91% | -9.65 [-14.50, -4.90] |
| Expert:R | 67.17% | 68.22% | 73.66% | 77.62% | 56.52% | 67.07% | -17.54 [-24.22, -10.90] |
| K-Platt | 83.93% | 84.11% | 90.64% | 85.31% | 82.61% | 83.96% | -0.78 [-2.33, +0.38] |
| Calibrated stack | 83.50% | 83.72% | 91.30% | 86.01% | 80.87% | 83.44% | -1.22 [-4.44, +1.87] |

Trong tám cấu hình cố định, bổ sung có điểm Macro-F1 cao nhất là K+G+H (84.31%). Đây là thứ hạng mô tả. Bảng factorial ghép cặp cấu hình chỉ khác một block để đọc ảnh hưởng trong từng tổ hợp. Stacking sửa 7 ca K sai và làm sai thêm 10 ca K đúng. So với hiệu chuẩn chỉ expert K, stacking đổi -0.43 điểm % Macro-F1, CI95% [-3.84, +2.70]. Oracle chọn đúng khi có ít nhất một dự đoán đúng trong tám cấu hình cố định và đạt 90.97% Macro-F1. Oracle dùng nhãn thật, nên số này chỉ đo độ bổ sung sẵn có của các quyết định.

Same-city dùng 122 người (115/7 theo nhãn) từ city duy nhất đủ hai lớp. `Same_city` lọc dự đoán OOF gốc. Trong phạm vi này, Macro-F1 của K là 64.03% và của K+G+H là 63.21%. `Same_city_refit` dùng tám cấu hình cố định và chỉ dùng người trong city này cho cả Train lẫn Test, với fold gốc. Sensitivity của K và K+G+H trong phép refit lần lượt là 0.00% và 0.00% ở ngưỡng 0,5. Độ phủ lớp thiểu số hạn chế diễn giải. Bảng within-source thêm AUC ghép cặp trong các nguồn có hai lớp, trọng số theo số cặp khác lớp.

Đối chứng hoán vị có 39 draw mỗi city hoặc site, giữ số người mỗi nhãn trong từng ô nguồn × fold. Fit lại cả tám cấu hình cố định, gồm tham chiếu residual theo nhãn hoán vị, và đối chiếu cả điểm lẫn chênh lệch với K trong cùng draw. Các draw tạo cùng vector nhãn có thể dùng chung kết quả fit và vẫn đóng góp từng lượt vào phân bố. Phân bố K khớp draw tương ứng ở audit lịch sử. id_city có p đuôi trên của ΔF1 bằng 0.575 (103 người trong ô hoán vị được). id_school_ppp có p đuôi trên của ΔF1 bằng 0.375 (11 người trong ô hoán vị được). Đối chứng này dành cho cấu hình cố định, và p theo từng phép so sánh chỉ mang tính mô tả. CI bootstrap dùng 5.000 lần lấy mẫu ghép cặp, phân tầng fold × nhãn, điều kiện trên các mô hình đã fit.

[Excel](P4-R.xlsx) · [CI](Paired_CI.csv) · [So sánh factorial](Factorial_edges.csv) · [Stacking và Platt](Stack_vs_Platt.csv) · [Biểu đồ CI](paired.png) · [Lỗi bổ sung](errors.png) · [Oracle](Oracle.csv) · [Same-city](Same_city.csv) · [Fit riêng trong city](Same_city_refit.csv) · [Đối chứng nguồn](Conditional_summary.csv) · [Cấu hình](CONFIG.json)

OOF theo người, log và checkpoint nằm trong `data/derived/himex_dg/P4-R/`. Tái lập bằng `.venv\Scripts\python.exe scripts/himex_dg/p4r.py`. Lệnh sử dụng lại cache P2/P3 và tiếp tục từ các fold hoặc draw đã lưu.
