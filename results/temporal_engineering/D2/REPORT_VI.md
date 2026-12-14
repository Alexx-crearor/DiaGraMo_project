# DiaGraMo · D2

Optuna dùng TPE seed cố định và successive halving với rung đầu ở epoch 3 rồi 6. Pruning chỉ dùng split inner đầu đã cố định. Hai ứng viên tham chiếu hoàn tất đủ ba split. Ứng viên còn lại được chọn theo BCE pooled inner OOF. Early stopping đánh giá BCE trên inner validation. Outer refit dùng trung vị epoch tốt nhất của ba split và không đọc Test trước khi chấm. Các trial hỗ trợ weight decay, dropout, kích thước batch và hidden, attention heads, BCE, label smoothing, focal loss, warmup, cosine và clipping. Checkpoint lưu optimizer/RNG mỗi epoch.

| Mô hình | Macro-F1 | ROC-AUC |
| --- | ---: | ---: |
| T0 | 71.32% | 80.75% |
| T2 | 73.21% | 78.64% |
| Duration-aware | 75.79% | 82.30% |
| Temporal tuned | 68.72% | 73.35% |
| Compact reference | 62.40% | 71.33% |

Cohort 258 người và sáu fold lịch sử. Ngưỡng 0,5. CI bootstrap ghép cặp theo fold × nhãn với 5.000 mẫu, điều kiện trên dự đoán đã fit. Audit nguồn chỉ có phạm vi ở các nguồn có hai nhãn.

[Excel](D2.xlsx) · [CI theo Temporal](vs_Temporal.csv) · [Source audit](Source_audit.csv) · [Error complementarity](Temporal_errors.csv) · [OOF](oof.png)
