# DiaGraMo · Phase 1 đang chạy

Các số liệu dưới đây thuộc B2 D5 full, outer fold 0, inner fold 0. Train và validation tách theo người. Cả hai mốc dùng tất cả cửa sổ T2.

| Epoch | BCE Train | BCE validation | Macro-F1 validation |
| --- | ---: | ---: | ---: |
| 8 | 0,6725 | 0,6695 | 51,54% |
| 22 | 0,4663 | 0,7253 | 58,30% |
| 50 | 0,1430 | 1,0745 | 59,01% |

Trong split này, kéo dài huấn luyện làm BCE Train giảm và BCE validation tăng ở ba mốc. Macro-F1 validation tăng tại ngưỡng 0,5. BCE validation thấp nhất là 0,6512 ở epoch 14. Lượt fit chạy tới epoch 50 theo minimum đã khóa và dừng với 36 epoch liên tiếp thiếu cải thiện. Việc chọn epoch refit vẫn cần cả ba inner folds. Chưa có dự đoán outer cho phép so sánh B2 kéo dài với E0.

Kiểm đếm khớp 31.697.746 điểm và 341.131 cửa sổ Train mỗi epoch. Bộ nhớ CUDA cấp phát đỉnh khoảng 297 MiB và dự trữ đỉnh 1.024 MiB trong lượt này.

[Đường học](Interim_inner_curves.png) · [CSV mốc validation](Interim_inner_milestones.csv) · [Giao thức](PROTOCOL_VI.md)
