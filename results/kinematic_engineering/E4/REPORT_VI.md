# E4 · Kinematic engineering

Expert global giữ pipeline LightGBM lịch sử. Tái dùng các expert task/nhóm E3 và thêm các expert Geometry và Hierarchical từ cache thăm dò P4-R. Meta model chỉ fit trên dự đoán inner OOF. So sánh Platt K-only, logistic L2, simplex trọng số không âm tổng bằng 1 và simplex điều chỉnh từng người theo khoảng cách xác suất tới 0,5. Ngưỡng 0,5 cố định. Tất cả phương pháp fusion được đánh giá riêng theo protocol đã khóa.

| Cấu hình | Macro-F1 | Accuracy | AUC | Sensitivity | Specificity | Balanced accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Historical | 84.72% | 84.88% | 90.69% | 86.01% | 83.48% | 84.75% |
| Global Platt | 84.69% | 84.88% | 90.67% | 86.71% | 82.61% | 84.66% |
| Constrained weighting | 83.53% | 83.72% | 90.86% | 85.31% | 81.74% | 83.53% |
| Confidence-aware fusion | 83.12% | 83.33% | 90.54% | 85.31% | 80.87% | 83.09% |
| Global + tasks ridge | 81.48% | 81.78% | 89.57% | 85.31% | 77.39% | 81.35% |
| Full regularized stack | 81.17% | 81.40% | 89.86% | 83.22% | 79.13% | 81.17% |

Điểm từng cấu hình là mô tả trên các outer fold lịch sử. Các dòng `Inner-selected` đánh giá quy trình chọn khóa trong Train. CI 95% ghép cặp dùng 5.000 lần bootstrap theo fold × nhãn, điều kiện trên dự đoán đã fit. Đánh giá nguồn dùng city/site sau khi chấm.

## Tổng hợp E0–E4

- E0 có điểm cao nhất theo mô tả là Historical, Macro-F1 84.72%. [E0](../E0/REPORT_VI.md)
- E1 có điểm cao nhất theo mô tả là Historical, Macro-F1 84.72%. [E1](../E1/REPORT_VI.md)
- E2 có điểm cao nhất theo mô tả là Historical, Macro-F1 84.72%. [E2](../E2/REPORT_VI.md)
- E3 có điểm cao nhất theo mô tả là Historical, Macro-F1 84.72%. [E3](../E3/REPORT_VI.md)
- E4 có điểm cao nhất theo mô tả là Historical, Macro-F1 84.72%. [E4](../E4/REPORT_VI.md)

Các fold đã được nghiên cứu trước. Cần cohort độc lập có cả hai nhóm ở nhiều nguồn để đánh giá khả năng lặp lại của chênh lệch.

[Excel](E4.xlsx) · [CI](Paired_CI.csv) · [Lỗi bổ sung](Complementarity.csv) · [Phân tích nguồn](Source_audit.csv) · [Biểu đồ](oof.png)
