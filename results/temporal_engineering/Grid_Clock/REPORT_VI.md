# DiaGraMo · Grid_Clock

Tái lập A2 Grid và Clock từ cùng cache. Grid đạt 83.55%, Clock đạt 85.45%. Δ +1.89 điểm % với CI95% [-0.14, +4.25]. Đổi đầu vào sang Clock với cây Grid đóng băng cho 83.55% và đổi 0 quyết định. Làm tròn timestamp thay đổi nội suy, đạo hàm và thứ tự các giá trị gần bằng nhau. Các phép so sánh cây đóng băng đo việc vượt ngưỡng split. Hai lần fit riêng còn có thể chọn split và đường đi khác. Đây là kiểm tra độ nhạy số học của A2 trên cùng cohort. Không dùng kết quả để chọn preprocessing Temporal.

| Mô hình | Macro-F1 | ROC-AUC |
| --- | ---: | ---: |
| grid fit / grid input | 83.55% | 90.08% |
| grid fit / clock input | 83.55% | 90.11% |
| clock fit / grid input | 85.45% | 89.95% |
| clock fit / clock input | 85.45% | 89.91% |

Cohort 258 người và sáu fold lịch sử. Ngưỡng 0,5. CI bootstrap ghép cặp theo fold × nhãn với 5.000 mẫu, điều kiện trên dự đoán đã fit. Audit nguồn chỉ có phạm vi ở các nguồn có hai nhãn.

[Excel](Grid_Clock.xlsx) · [CI theo Temporal](vs_Temporal.csv) · [Source audit](Source_audit.csv) · [Error complementarity](Temporal_errors.csv) · [OOF](oof.png)
