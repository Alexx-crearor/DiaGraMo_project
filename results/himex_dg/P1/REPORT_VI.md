# P1 · HiMEX-DG

Bảy họ mô hình được đánh giá riêng. Mỗi outer fold có thêm một lựa chọn giữa các họ dựa trên inner CV. Các foundation model dùng checkpoint công khai và phân tích local.

| Mô hình | Macro-F1 | Accuracy | ROC-AUC | Sensitivity | Specificity | Balanced accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CatBoost | 81.74% | 81.78% | 89.98% | 78.32% | 86.09% | 82.20% |
| inner_selected | 81.23% | 81.40% | 90.07% | 81.82% | 80.87% | 81.34% |
| SVM | 80.01% | 80.23% | 85.22% | 81.82% | 78.26% | 80.04% |
| TabPFN | 79.67% | 80.23% | 87.53% | 87.41% | 71.30% | 79.36% |
| TabICL | 79.55% | 80.23% | 87.59% | 88.81% | 69.57% | 79.19% |
| ElasticNet | 79.07% | 79.46% | 84.10% | 83.92% | 73.91% | 78.91% |
| LightGBM | 78.48% | 78.68% | 87.92% | 79.72% | 77.39% | 78.56% |
| EBM | 78.13% | 78.68% | 85.67% | 85.31% | 70.43% | 77.87% |

Quy trình chọn bằng inner CV sử dụng Kinematic/CatBoost (3/6), Kinematic/LightGBM (1/6), Kinematic/TabPFN (2/6). So với baseline lịch sử, Δ Macro-F1 là -3.48 điểm %, khoảng ghép cặp 95% [-7.05, +0.07]. Bootstrap theo người, phân tầng fold × nhãn, 5.000 lần. Khoảng này điều kiện trên các dự đoán OOF đã fit.

City/site chỉ dùng để kiểm toán hậu nghiệm. Bảng nguồn ghi overlap và AUC cặp trong nguồn. CV dùng các fold lịch sử đã xem, với phạm vi thăm dò. [Kết quả P0 và đối chứng nguồn](../P0/REPORT_VI.md)

[Excel](P1.xlsx) · [Cấu hình](CONFIG.json) · [Lựa chọn từng fold](Selections.csv) · [CI](Paired_CI.csv) · [Lỗi bổ sung](Complementarity.csv) · [Nguồn](Source_audit.csv) · [Biểu đồ](macro_f1.png)
