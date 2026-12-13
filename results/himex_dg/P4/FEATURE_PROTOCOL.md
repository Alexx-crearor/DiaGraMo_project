# P4 · Cross-task residual

- **Yêu cầu tốc độ và độ chính xác.** Đối chiếu fast với precise của small spiral, lower loops và combined loops.
- **Thang tọa độ.** Đối chiếu big spiral fast và small spiral fast.
- **Từ graphomotor sang viết.** Dùng trung bình các đặc trưng vận động của small spiral precise, lower loops precise, combined loops precise, saw fast và rainbow fast làm đầu vào tham chiếu cho copy và dictation. Đây là một quan hệ dự đoán giữa các task theo protocol.

So sánh thời lượng stroke, chiều dài, tốc độ, đỉnh vận tốc, jerk và pressure–speed coordination. Hiệu tuyệt đối và log-ratio ổn định hóa `log(1+target) - log(1+reference)` mô tả mức thay đổi. Với tương quan có dấu, dùng hiệu có dấu cả trong block tham chiếu.

Trong mỗi lượt fit, ridge đa đầu ra học các quan hệ tham chiếu từ Group 0 của tập fit. Ba subfold bên trong tập fit tạo residual cross-fit cho các hàng Train. Với tập validation hoặc outer Test, ridge chỉ đọc các control của Train tương ứng. Các subfold này phục vụ dựng đặc trưng và nằm bên trong mỗi lượt chọn mô hình. City/site nằm ngoài predictor.

Phép kiểm soát nguồn dùng một cấu hình cố định trên đủ bốn block, LightGBM mức 1 và 48 đặc trưng chọn trong Train, ngưỡng 0,5. Với từng city hoặc site, chạy 39 hoán vị nhãn trong ô nguồn × fold. Dựng lại residual, chọn lại đặc trưng và fit lại classifier theo nhãn giả định của mỗi lượt. So sánh với điểm quan sát của cấu hình cố định. Seed sinh qua `SeedSequence([42004, field_index, replicate])`. Kiểm định này thuộc riêng cấu hình cố định và điều kiện trao đổi nhãn bị giới hạn khi ít ô có cả hai lớp. [Tóm tắt đối chứng](Conditional_summary.csv)
