# DiaGraMo · D1

Giữ các đối chứng lịch sử trên đúng 258 người và phát lại checkpoint. Thí nghiệm learning curve và ba seed dùng một inner split của outer fold 0. Chấm validation theo epoch, đồng thời lưu BCE online, gradient trước clip, tỷ lệ clip, tốc độ học và thời gian. Các checkpoint D1 dùng bộ CNN + attention gọn với sáu cửa sổ chọn đều mỗi task. Bộ chọn cửa sổ giữ cadence T2 và không dùng nhãn. T0/T2/Duration-aware lịch sử vẫn dùng đầy đủ patch. [Learning curves](learning_curves.png)

| Mô hình | Macro-F1 | ROC-AUC |
| --- | ---: | ---: |
| T0 | 71.32% | 80.75% |
| T2 | 73.21% | 78.64% |
| Duration-aware | 75.79% | 82.30% |

Cohort 258 người và sáu fold lịch sử. Ngưỡng 0,5. CI bootstrap ghép cặp theo fold × nhãn với 5.000 mẫu, điều kiện trên dự đoán đã fit. Audit nguồn chỉ có phạm vi ở các nguồn có hai nhãn.

[Excel](D1.xlsx) · [CI theo Temporal](vs_Temporal.csv) · [Source audit](Source_audit.csv) · [Error complementarity](Temporal_errors.csv) · [OOF](oof.png)

Kiểm tra thêm trên một recording participant trong mỗi outer fold của cả ba đối chứng. Thay giá trị chỉ ở padding không làm đổi xác suất hay vector cuối. Bảng shape ghi point, CNN, window, stroke, task và participant. Với Stroke Transformer có thêm shape attention theo stroke. [Padding lịch sử](Historical_mask_audit.csv) · [Tensor lịch sử](Historical_shapes.csv)
