# DiaGraMo · Audit và kiểm tra kỹ thuật

D5 full lịch sử có 14,882 tham số. Panel6 và Panel12 giữ trung vị 4.04% và 7.75% số điểm. Đối chứng full có đủ điểm và cửa sổ trong tất cả epoch đã lưu. BCE train ở epoch đầu và cuối của từng fold có trong bảng. Validation ở Phase 1 dùng inner folds để kiểm tra liệu kéo dài huấn luyện có cải thiện tổng quát hóa.

Phép tính D5 cho một stroke token gộp tổng CNN theo số mẫu qua mọi bin. Khi dùng cùng mask, tổng qua các bin bằng phép lấy mean trực tiếp. Kiểm tra số học với 1/2/4/8/16 bin khớp đến sai số làm tròn. Mô hình sửa đưa nhiều token qua attention trước khi gộp.

Context 64 stroke của D5 chỉ được benchmark trong nghiên cứu trước. Pilot full cũ ghi 294 MiB với context 4 và 294 MiB với context 64. Kết quả đầu tiên không chứng minh context dài cải thiện độ chính xác. QA của nhánh mới dùng riêng dữ liệu inner Train và không chọn mô hình từ kết quả Test.

[Kiểm tra QA](Checks.csv) · [GPU](GPU_profile.csv) · [D5 lịch sử](D5_historical_curves.csv) · [Tương đương pooling](D5_pooling_equivalence.csv) · [Protocol](../PROTOCOL_VI.md)
