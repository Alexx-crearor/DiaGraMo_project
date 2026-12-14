# E3 · Kinematic engineering

Đánh giá 14 expert theo task, năm expert theo nhóm task, quy trình chọn expert bằng inner CV và logistic L2 fit trên logits inner OOF của 14 task. Early fusion đủ 1.036 chiều là đối chứng lịch sử.

| Cấu hình | Macro-F1 | Accuracy | AUC | Sensitivity | Specificity | Balanced accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Historical | 84.72% | 84.88% | 90.69% | 86.01% | 83.48% | 84.75% |
| Task stacking | 79.19% | 79.46% | 88.59% | 81.82% | 76.52% | 79.17% |
| Writing | 78.51% | 78.68% | 86.76% | 79.02% | 78.26% | 78.64% |
| Inner-selected expert | 76.84% | 77.13% | 84.93% | 79.72% | 73.91% | 76.82% |
| copy | 75.68% | 75.97% | 84.64% | 78.32% | 73.04% | 75.68% |
| Graphomotor | 70.46% | 71.32% | 75.98% | 79.72% | 60.87% | 70.29% |
| Fast | 68.68% | 69.77% | 75.09% | 79.72% | 57.39% | 68.56% |
| RCFT-recognition | 68.50% | 69.38% | 73.63% | 77.62% | 59.13% | 68.38% |
| dictation | 67.66% | 68.22% | 75.04% | 73.43% | 61.74% | 67.58% |
| RCFT | 67.08% | 67.83% | 75.51% | 74.83% | 59.13% | 66.98% |
| Precise | 65.49% | 66.28% | 68.31% | 73.43% | 57.39% | 65.41% |
| RCFT-recall | 62.49% | 63.18% | 68.55% | 69.23% | 55.65% | 62.44% |
| lower-loops-fast | 61.26% | 62.02% | 67.05% | 68.53% | 53.91% | 61.22% |
| lower-loops-precise | 60.73% | 61.63% | 65.58% | 69.23% | 52.17% | 60.70% |
| small-spiral-precise | 59.33% | 60.08% | 60.69% | 66.43% | 52.17% | 59.30% |
| big-spiral-fast | 58.70% | 59.69% | 67.06% | 67.83% | 49.57% | 58.70% |
| small-spiral-fast | 58.59% | 59.69% | 66.77% | 68.53% | 48.70% | 58.61% |
| upper-loops-fast | 58.25% | 59.30% | 63.61% | 67.83% | 48.70% | 58.26% |
| combined-loops-precise | 58.03% | 59.30% | 60.49% | 69.23% | 46.96% | 58.09% |
| rainbow-fast | 57.66% | 58.53% | 58.74% | 65.73% | 49.57% | 57.65% |
| saw-fast | 55.91% | 56.59% | 55.99% | 62.24% | 49.57% | 55.90% |
| combined-loops-fast | 50.36% | 51.94% | 52.48% | 62.94% | 38.26% | 50.60% |

Điểm từng cấu hình là mô tả trên các outer fold lịch sử. Các dòng `Inner-selected` đánh giá quy trình chọn khóa trong Train. CI 95% ghép cặp dùng 5.000 lần bootstrap theo fold × nhãn, điều kiện trên dự đoán đã fit. Đánh giá nguồn dùng city/site sau khi chấm.

[Excel](E3.xlsx) · [CI](Paired_CI.csv) · [Lỗi bổ sung](Complementarity.csv) · [Phân tích nguồn](Source_audit.csv) · [Biểu đồ](oof.png)
