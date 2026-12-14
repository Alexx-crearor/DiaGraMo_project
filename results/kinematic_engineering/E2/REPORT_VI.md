# E2 · Kinematic engineering

Ablation kiểm tra từng nhóm riêng và tác động khi bỏ từng nhóm khỏi Kinematic. Các selector fit trong từng lượt Train. Correlation pruning giữ một đại diện theo độ liên hệ nhãn khi |r| ≥0,90. mRMR dùng relevance point-biserial và redundancy Pearson trung bình. Stability xếp theo tần suất trong 32 mẫu con phân tầng. Giới hạn được chọn trong inner CV. Bảng nguồn mô tả phần tổng bình phương giải thích bởi các nguồn có ít nhất năm người, trong từng phạm vi nhãn. Source không được dùng để chọn cột hay dự đoán.

| Cấu hình | Macro-F1 | Accuracy | AUC | Sensitivity | Specificity | Balanced accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Historical | 84.72% | 84.88% | 90.69% | 86.01% | 83.48% | 84.75% |
| Without lifts | 83.47% | 83.72% | 90.70% | 86.71% | 80.00% | 83.36% |
| Without jerk | 83.02% | 83.33% | 90.27% | 87.41% | 78.26% | 82.84% |
| Without peaks | 82.74% | 82.95% | 90.47% | 84.62% | 80.87% | 82.74% |
| Without acceleration | 82.71% | 82.95% | 90.84% | 85.31% | 80.00% | 82.66% |
| Without velocity | 82.39% | 82.56% | 90.14% | 83.22% | 81.74% | 82.48% |
| Without orientation | 82.37% | 82.56% | 89.72% | 83.92% | 80.87% | 82.39% |
| correlation | 82.33% | 82.56% | 88.50% | 84.62% | 80.00% | 82.31% |
| Without curvature | 81.89% | 82.17% | 90.69% | 85.31% | 78.26% | 81.79% |
| Without pressure | 81.10% | 81.40% | 89.83% | 84.62% | 77.39% | 81.00% |
| Without fft | 80.76% | 81.01% | 89.63% | 83.22% | 78.26% | 80.74% |
| Without energy | 80.32% | 80.62% | 89.94% | 83.92% | 76.52% | 80.22% |
| Without trajectory | 80.19% | 80.62% | 88.90% | 86.01% | 73.91% | 79.96% |
| Without statistics | 80.07% | 80.23% | 88.70% | 80.42% | 80.00% | 80.21% |
| mRMR | 78.82% | 79.07% | 85.93% | 81.12% | 76.52% | 78.82% |
| stability | 77.66% | 77.91% | 84.14% | 79.72% | 75.65% | 77.69% |
| Only fft | 75.91% | 76.36% | 81.92% | 81.12% | 70.43% | 75.78% |
| Only trajectory | 74.33% | 74.81% | 81.76% | 79.72% | 68.70% | 74.21% |
| Only statistics | 71.17% | 71.71% | 75.41% | 76.92% | 65.22% | 71.07% |
| Only peaks | 68.81% | 69.38% | 73.41% | 74.83% | 62.61% | 68.72% |
| Only lifts | 68.02% | 68.60% | 73.81% | 74.13% | 61.74% | 67.93% |
| Only orientation | 66.72% | 67.44% | 72.59% | 74.13% | 59.13% | 66.63% |
| Only energy | 66.11% | 67.05% | 72.16% | 75.52% | 56.52% | 66.02% |
| Only acceleration | 64.14% | 64.73% | 70.13% | 69.93% | 58.26% | 64.10% |
| Only curvature | 62.13% | 63.18% | 67.33% | 72.03% | 52.17% | 62.10% |
| Only pressure | 60.71% | 61.24% | 66.83% | 65.73% | 55.65% | 60.69% |
| Only velocity | 60.71% | 61.24% | 62.38% | 65.73% | 55.65% | 60.69% |
| Only jerk | 60.03% | 60.85% | 65.73% | 67.83% | 52.17% | 60.00% |

Điểm từng cấu hình là mô tả trên các outer fold lịch sử. Các dòng `Inner-selected` đánh giá quy trình chọn khóa trong Train. CI 95% ghép cặp dùng 5.000 lần bootstrap theo fold × nhãn, điều kiện trên dự đoán đã fit. Đánh giá nguồn dùng city/site sau khi chấm.

[Excel](E2.xlsx) · [CI](Paired_CI.csv) · [Lỗi bổ sung](Complementarity.csv) · [Phân tích nguồn](Source_audit.csv) · [Biểu đồ](oof.png)

## Kiểm tra từng đặc trưng

Bảng eta² theo từng cột dùng những nguồn có ít nhất năm người trong phạm vi đang xét. Bảng support ghi cả phạm vi thiếu ít nhất hai nguồn đủ cỡ mẫu. Trong Group 0, city không có độ phủ để ước lượng liên hệ. Correlation audit tính riêng trên Train của sáu outer fold và đếm số cột có ít nhất một cột khác với |r| ≥ 0,90, trong và ngoài nhóm đặc trưng. Những đối chiếu này mô tả dữ liệu quan sát, và city/site không được dùng để lọc predictor.

[Eta² theo đặc trưng](Feature_source_eta.csv) · [Độ phủ nguồn](Feature_source_support.csv) · [Dư thừa theo fold](Feature_redundancy.csv)
