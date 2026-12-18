# DiaGraMo · Phase 1 đang chạy

Các số liệu dưới đây thuộc B2 D5 full, outer fold 0, inner fold 0. Train và validation tách theo người. Cả hai mốc dùng tất cả cửa sổ T2.

| Epoch | BCE Train | BCE validation | Macro-F1 validation |
| --- | ---: | ---: | ---: |
| 8 | 0,6725 | 0,6695 | 51,54% |
| 22 | 0,4663 | 0,7253 | 58,30% |

Trong split này, tăng số epoch làm BCE Train giảm và BCE validation tăng giữa hai mốc. Macro-F1 validation tăng tại ngưỡng 0,5. Việc chọn epoch dùng BCE trong inner CV và cần đủ ba inner folds. Chưa có dự đoán outer cho phép so sánh B2 kéo dài với E0.

[CSV mốc validation](Interim_inner_milestones.csv) · [Giao thức](PROTOCOL_VI.md)
