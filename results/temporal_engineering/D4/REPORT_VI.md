# DiaGraMo · D4

Masked Signal Modeling dự đoán tọa độ, pressure và speed trên span contact bị che, với halo hai mẫu cho kênh dẫn xuất. Contrastive Learning dùng hai view của cùng cửa sổ tạo bằng xoay cứng và gain áp lực, loại các cửa sổ cùng người khỏi tập âm. Mỗi tập inner Train có checkpoint SSL riêng, và outer Train được pretrain lại sau khi chốt. Không dùng nhãn bệnh trong loss SSL. Frozen giữ hai CNN convolution cố định, còn readout và head được fit. Fine-tuning mở toàn backbone. So sánh cả năm lựa chọn đã khóa và quy trình chọn bằng BCE inner. Ngân sách SSL nhỏ và chỉ trên các cửa sổ được lấy mẫu.

| Mô hình | Macro-F1 | ROC-AUC |
| --- | ---: | ---: |
| T0 | 71.32% | 80.75% |
| T2 | 73.21% | 78.64% |
| Duration-aware | 75.79% | 82.30% |
| Scratch | 65.50% | 70.43% |
| Masked frozen | 48.90% | 53.57% |
| Masked fine-tune | 61.52% | 67.23% |
| Contrastive frozen | 49.61% | 55.12% |
| Contrastive fine-tune | 63.87% | 69.88% |
| SSL inner-selected | 61.22% | 67.03% |

Cohort 258 người và sáu fold lịch sử. Ngưỡng 0,5. CI bootstrap ghép cặp theo fold × nhãn với 5.000 mẫu, điều kiện trên dự đoán đã fit. Audit nguồn chỉ có phạm vi ở các nguồn có hai nhãn.

[Excel](D4.xlsx) · [CI theo Temporal](vs_Temporal.csv) · [Source audit](Source_audit.csv) · [Error complementarity](Temporal_errors.csv) · [OOF](oof.png)
