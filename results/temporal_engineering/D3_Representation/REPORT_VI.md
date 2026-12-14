# DiaGraMo · D3_Representation

Thay từng yếu tố trên cấu hình D2 của từng outer Train. So sánh window 64/128/256, tokens 2/4/8/16, stride 2/4/8, learned/mean/max pooling, sáu hoặc 12 cửa sổ mỗi task, bỏ từng nhóm kênh và augmentation. Screen 5 epoch trên inner split đầu, giữ cấu hình tham chiếu và hai cấu hình có BCE thấp nhất. Ba finalist được chấm đủ ba inner fold trước khi chọn. Layer probes dùng ridge cố định và đo mức giải mã target trên người validation, với bốn biểu diễn cùng cửa sổ. Bỏ clock tường minh vẫn giữ thứ tự và cadence cửa sổ. Augmentation xoay đồng thời tọa độ, vận tốc, gia tốc và đổi gain áp lực. Mẫu không phủ toàn recording, nên phạm vi kết luận là bộ cửa sổ GPU đã khóa. Các convolution lớn dùng unfold/GEMM tương đương đã đối chiếu forward và gradient. [Thời gian window 256](Long_window_runtime.csv)

| Mô hình | Macro-F1 | ROC-AUC |
| --- | ---: | ---: |
| T0 | 71.32% | 80.75% |
| T2 | 73.21% | 78.64% |
| Duration-aware | 75.79% | 82.30% |
| Representation selected | 65.86% | 74.97% |

Cohort 258 người và sáu fold lịch sử. Ngưỡng 0,5. CI bootstrap ghép cặp theo fold × nhãn với 5.000 mẫu, điều kiện trên dự đoán đã fit. Audit nguồn chỉ có phạm vi ở các nguồn có hai nhãn.

[Excel](D3_Representation.xlsx) · [CI theo Temporal](vs_Temporal.csv) · [Source audit](Source_audit.csv) · [Error complementarity](Temporal_errors.csv) · [OOF](oof.png)
