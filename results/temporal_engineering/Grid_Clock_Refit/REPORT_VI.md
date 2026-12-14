# DiaGraMo · Grid_Clock_Refit

Bổ sung đối chứng Grid–Clock giữ nguyên Kinematic. Tráo riêng block Nonlinear, Modulation hoặc cả hai giữa hai feature matrix đã có. Hai phép refit làm tròn 10 chữ số chỉ tác động block mới. Ordinal entropy dùng thứ hạng speed của ba điểm liên tiếp, có thể đổi vì sai số rất nhỏ khi speed bằng hoặc gần bằng nhau. Modulation chuẩn hóa phân bố năng lượng envelope, nên tín hiệu có envelope rất nhỏ cũng có thể đổi tỷ trọng phổ. Các can thiệp này đo tương tác giữa độ nhạy của descriptor và bước phân bin/fit cây. Đây là phân tích thăm dò từ A2 đã hoàn tất.

| Mô hình | Macro-F1 | ROC-AUC |
| --- | ---: | ---: |
| Grid | 83.55% | 90.08% |
| Clock | 85.45% | 89.91% |
| Grid + Clock ordinal and modulation | 83.96% | 90.56% |
| Clock + Grid ordinal and modulation | 84.36% | 89.76% |
| Grid + Clock Nonlinear | 83.55% | 90.52% |
| Grid + Clock Modulation | 84.66% | 90.77% |
| Grid rounded 10 digits | 83.96% | 90.15% |
| Clock rounded 10 digits | 84.31% | 90.02% |

Cohort 258 người và sáu fold lịch sử. Ngưỡng 0,5. CI bootstrap ghép cặp theo fold × nhãn với 5.000 mẫu, điều kiện trên dự đoán đã fit. Audit nguồn chỉ có phạm vi ở các nguồn có hai nhãn.

[Excel](Grid_Clock_Refit.xlsx) · [CI theo Temporal](vs_Temporal.csv) · [Source audit](Source_audit.csv) · [Error complementarity](Temporal_errors.csv) · [OOF](oof.png)
