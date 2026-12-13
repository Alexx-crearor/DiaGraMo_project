# P2 · HiMEX-DG

Biểu diễn hình học được xây riêng theo họ task. So sánh Kinematic với Geometry theo thời gian vật lý, theo độ dài cung, và các tổ hợp tương ứng.

| Mô hình | Macro-F1 | Accuracy | ROC-AUC | Sensitivity | Specificity | Balanced accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Kinematic+GeoArc | 82.64% | 82.95% | 87.80% | 86.71% | 78.26% | 82.49% |
| Kinematic+GeoTime+GeoArc | 80.76% | 81.01% | 87.06% | 83.22% | 78.26% | 80.74% |
| Kinematic+GeoTime | 80.35% | 80.62% | 84.76% | 83.22% | 77.39% | 80.30% |
| inner_selected | 79.44% | 79.84% | 85.12% | 84.62% | 73.91% | 79.26% |
| Kinematic | 78.55% | 79.07% | 83.98% | 85.31% | 71.30% | 78.31% |
| GeoArc | 69.23% | 69.77% | 76.27% | 74.83% | 63.48% | 69.15% |
| GeoTime | 62.49% | 63.18% | 70.57% | 69.23% | 55.65% | 62.44% |

Quy trình chọn bằng inner CV sử dụng Kinematic/ElasticNet (3/6), Kinematic/LightGBM (1/6), Kinematic+GeoTime/ElasticNet (1/6), Kinematic+GeoTime+GeoArc/ElasticNet (1/6). So với baseline lịch sử, Δ Macro-F1 là -5.27 điểm %, khoảng ghép cặp 95% [-10.12, -0.57]. Bootstrap theo người, phân tầng fold × nhãn, 5.000 lần. Khoảng này điều kiện trên các dự đoán OOF đã fit.

City/site chỉ dùng để kiểm toán hậu nghiệm. Bảng nguồn ghi overlap và AUC cặp trong nguồn. CV dùng các fold lịch sử đã xem, với phạm vi thăm dò. [Kết quả P0 và đối chứng nguồn](../P0/REPORT_VI.md)

[Excel](P2.xlsx) · [Cấu hình](CONFIG.json) · [Lựa chọn từng fold](Selections.csv) · [CI](Paired_CI.csv) · [Lỗi bổ sung](Complementarity.csv) · [Nguồn](Source_audit.csv) · [Biểu đồ](macro_f1.png)

[Chi tiết biểu diễn](FEATURE_PROTOCOL.md)
