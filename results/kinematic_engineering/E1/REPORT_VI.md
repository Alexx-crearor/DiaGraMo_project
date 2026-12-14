# E1 · Kinematic engineering

Ngân sách cố định 12 thử nghiệm Optuna cho mỗi họ và outer fold, gồm cấu hình tham chiếu ở lượt đầu. LightGBM và XGBoost dùng cấu hình lịch sử, CatBoost dùng cấu hình tham chiếu P1. Optuna TPE chỉ đọc kết quả inner CV. Chọn bằng inner macro-F1 tại ngưỡng 0,5 rồi phá hòa bằng AUC. Quy trình `Inner-selected family` gồm cả quyết định chọn họ.

| Cấu hình | Macro-F1 | Accuracy | AUC | Sensitivity | Specificity | Balanced accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Historical | 84.72% | 84.88% | 90.69% | 86.01% | 83.48% | 84.75% |
| XGBoost | 84.63% | 84.88% | 90.82% | 88.11% | 80.87% | 84.49% |
| Inner-selected family | 83.84% | 84.11% | 90.82% | 87.41% | 80.00% | 83.71% |
| LightGBM | 83.55% | 83.72% | 91.29% | 84.62% | 82.61% | 83.61% |
| CatBoost | 83.43% | 83.72% | 90.05% | 87.41% | 79.13% | 83.27% |

Điểm từng cấu hình là mô tả trên các outer fold lịch sử. Các dòng `Inner-selected` đánh giá quy trình chọn khóa trong Train. CI 95% ghép cặp dùng 5.000 lần bootstrap theo fold × nhãn, điều kiện trên dự đoán đã fit. Đánh giá nguồn dùng city/site sau khi chấm.

[Excel](E1.xlsx) · [CI](Paired_CI.csv) · [Lỗi bổ sung](Complementarity.csv) · [Phân tích nguồn](Source_audit.csv) · [Biểu đồ](oof.png)
