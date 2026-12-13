# P3 · HiMEX-DG

Biểu diễn gộp theo điểm, pha gia tốc/giảm tốc, stroke, task và participant. So sánh biểu diễn motor với Kinematic và Geometry. Mô hình phân loại vẫn dạng tabular.

| Mô hình | Macro-F1 | Accuracy | ROC-AUC | Sensitivity | Specificity | Balanced accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| inner_selected | 80.65% | 81.01% | 84.50% | 85.31% | 75.65% | 80.48% |
| Kinematic | 78.55% | 79.07% | 83.98% | 85.31% | 71.30% | 78.31% |
| Kinematic+Geometry+Hierarchical | 78.28% | 78.68% | 84.60% | 83.22% | 73.04% | 78.13% |
| Kinematic+Hierarchical | 76.80% | 77.13% | 83.94% | 80.42% | 73.04% | 76.73% |
| Geometry+Hierarchical | 74.44% | 74.81% | 80.61% | 78.32% | 70.43% | 74.38% |
| Hierarchical | 73.78% | 74.03% | 82.00% | 75.52% | 72.17% | 73.85% |
| Geometry | 68.94% | 69.77% | 76.04% | 77.62% | 60.00% | 68.81% |

Quy trình chọn bằng inner CV sử dụng Kinematic/ElasticNet (1/6), Kinematic/LightGBM (1/6), Kinematic+Geometry+Hierarchical/ElasticNet (1/6), Kinematic+Hierarchical/ElasticNet (1/6), Kinematic+Hierarchical/LightGBM (2/6). So với baseline lịch sử, Δ Macro-F1 là -4.06 điểm %, khoảng ghép cặp 95% [-8.77, +0.65]. Bootstrap theo người, phân tầng fold × nhãn, 5.000 lần. Khoảng này điều kiện trên các dự đoán OOF đã fit.

City/site chỉ dùng để kiểm toán hậu nghiệm. Bảng nguồn ghi overlap và AUC cặp trong nguồn. CV dùng các fold lịch sử đã xem, với phạm vi thăm dò. [Kết quả P0 và đối chứng nguồn](../P0/REPORT_VI.md)

[Excel](P3.xlsx) · [Cấu hình](CONFIG.json) · [Lựa chọn từng fold](Selections.csv) · [CI](Paired_CI.csv) · [Lỗi bổ sung](Complementarity.csv) · [Nguồn](Source_audit.csv) · [Biểu đồ](macro_f1.png)

[Chi tiết biểu diễn](FEATURE_PROTOCOL.md)
