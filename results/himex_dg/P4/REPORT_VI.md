# P4 · HiMEX-DG

Ablation gồm mọi tập con khác rỗng của Kinematic, Geometry, Hierarchical và Cross-task. Reference ridge fit trên Group 0 trong từng tập Train. Cross-fitting tạo residual cho Train; reference fit trên toàn bộ Train phù hợp tạo residual cho tập đánh giá.

| Mô hình | Macro-F1 | Accuracy | ROC-AUC | Sensitivity | Specificity | Balanced accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Kinematic+Geometry | 80.76% | 81.01% | 87.06% | 83.22% | 78.26% | 80.74% |
| inner_selected | 79.16% | 79.46% | 84.74% | 82.52% | 75.65% | 79.08% |
| Kinematic | 78.55% | 79.07% | 83.98% | 85.31% | 71.30% | 78.31% |
| Kinematic+Hierarchical+CrossTask | 78.41% | 78.68% | 84.30% | 81.12% | 75.65% | 78.39% |
| Kinematic+CrossTask | 78.33% | 78.68% | 86.76% | 82.52% | 73.91% | 78.22% |
| Kinematic+Geometry+Hierarchical | 78.28% | 78.68% | 84.60% | 83.22% | 73.04% | 78.13% |
| Kinematic+Geometry+CrossTask | 78.28% | 78.68% | 84.93% | 83.22% | 73.04% | 78.13% |
| Kinematic+Geometry+Hierarchical+CrossTask | 77.07% | 77.52% | 84.71% | 82.52% | 71.30% | 76.91% |
| Kinematic+Hierarchical | 76.80% | 77.13% | 83.94% | 80.42% | 73.04% | 76.73% |
| Hierarchical+CrossTask | 75.59% | 75.97% | 79.70% | 79.72% | 71.30% | 75.51% |
| Geometry+Hierarchical | 74.44% | 74.81% | 80.61% | 78.32% | 70.43% | 74.38% |
| Hierarchical | 73.78% | 74.03% | 82.00% | 75.52% | 72.17% | 73.85% |
| Geometry+Hierarchical+CrossTask | 70.25% | 70.93% | 80.22% | 77.62% | 62.61% | 70.12% |
| Geometry+CrossTask | 69.38% | 70.16% | 75.32% | 77.62% | 60.87% | 69.25% |
| Geometry | 68.94% | 69.77% | 76.04% | 77.62% | 60.00% | 68.81% |
| CrossTask | 68.59% | 69.38% | 75.26% | 76.92% | 60.00% | 68.46% |

Quy trình chọn bằng inner CV sử dụng Kinematic/LightGBM (1/6), Kinematic+CrossTask/ElasticNet (2/6), Kinematic+Geometry/ElasticNet (1/6), Kinematic+Geometry+CrossTask/ElasticNet (1/6), Kinematic+Hierarchical/LightGBM (1/6). So với baseline lịch sử, Δ Macro-F1 là -5.56 điểm %, khoảng ghép cặp 95% [-10.46, -0.83]. Bootstrap theo người, phân tầng fold × nhãn, 5.000 lần. Khoảng này điều kiện trên các dự đoán OOF đã fit.

City/site chỉ dùng để kiểm toán hậu nghiệm. Bảng nguồn ghi overlap và AUC cặp trong nguồn. CV dùng các fold lịch sử đã xem, với phạm vi thăm dò. [Kết quả P0 và đối chứng nguồn](../P0/REPORT_VI.md)

[Excel](P4.xlsx) · [Cấu hình](CONFIG.json) · [Lựa chọn từng fold](Selections.csv) · [CI](Paired_CI.csv) · [Lỗi bổ sung](Complementarity.csv) · [Nguồn](Source_audit.csv) · [Biểu đồ](macro_f1.png)

[Chi tiết biểu diễn](FEATURE_PROTOCOL.md)

## Tổng hợp P0–P4

| Phase | Quy trình | Macro-F1 | Accuracy | ROC-AUC |
| --- | --- | ---: | ---: | ---: |
| P0 | Historical LightGBM | 84.72% | 84.88% | 90.69% |
| P1 | inner_selected | 81.23% | 81.40% | 90.07% |
| P2 | inner_selected | 79.44% | 79.84% | 85.12% |
| P3 | inner_selected | 80.65% | 81.01% | 84.50% |
| P4 | inner_selected | 79.16% | 79.46% | 84.74% |

Quy trình HiMEX-DG chọn qua inner CV chưa đạt mục tiêu >90% trên OOF. Khoảng CI so với baseline nằm phía dưới 0. Sáu fold dùng cấu hình Kinematic/LightGBM (1/6), Kinematic+CrossTask/ElasticNet (2/6), Kinematic+Geometry/ElasticNet (1/6), Kinematic+Geometry+CrossTask/ElasticNet (1/6), Kinematic+Hierarchical/LightGBM (1/6). Tên cấu hình cao nhất trên outer OOF chỉ là thông tin mô tả.

Chênh lệch cấu hình đủ bốn thành phần so với từng cấu hình bỏ một thành phần, mỗi cấu hình được chỉnh bằng inner CV.

- Kinematic chênh +6.82 điểm %, CI 95% [+1.98, +11.71].
- Geometry chênh -1.34 điểm %, CI 95% [-5.95, +3.06].
- Hierarchical chênh -1.21 điểm %, CI 95% [-5.42, +2.75].
- CrossTask chênh -1.21 điểm %, CI 95% [-4.72, +2.33].

Cross-task residual mô tả độ lệch so với tham chiếu Group 0 dưới các điều kiện vốn có của protocol. Chênh lệch nhiệm vụ đồng thời có thể phản ánh nội dung, yêu cầu tốc độ, quy mô và tuyển mẫu. Dùng cùng thiết bị và protocol ở nhiều nguồn có cả hai nhóm để kiểm tra khả năng tổng quát hóa trên cohort độc lập.

[P0](../P0/REPORT_VI.md) · [P1](../P1/REPORT_VI.md) · [P2](../P2/REPORT_VI.md) · [P3](../P3/REPORT_VI.md) · [Đóng góp từng thành phần](Full_minus_ablation.csv)

## Đối chứng nguồn trên cấu hình cố định

- id_city có 103 người trong ô hoán vị được. Macro-F1 quan sát 74.28%, null trung vị 74.07%, p đuôi trên 0.475.
- id_school_ppp có 11 người trong ô hoán vị được. Macro-F1 quan sát 74.28%, null trung vị 75.22%, p đuôi trên 0.850.

Kết quả áp dụng cho cấu hình chẩn đoán cố định, khác câu hỏi đánh giá quy trình chọn bằng inner CV. Giữ nguyên số người mỗi nhóm trong từng ô nguồn × fold. [Phân bố null](Conditional_null.csv) · [Tóm tắt](Conditional_summary.csv)
