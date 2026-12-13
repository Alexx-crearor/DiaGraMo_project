# P3 · Phân cấp motor

Từ point, tách stroke bằng trạng thái bút và timestamp như P2. Nội suy mỗi stroke về lưới thời gian, lấy đạo hàm của tọa độ để ước lượng tốc độ, gia tốc và jerk. Phân tách motor phase từ các đoạn liên tiếp có cùng dấu gia tốc tiếp tuyến. Tóm tắt số pha, thời lượng tương đối, biên độ gia tốc trong pha tăng/giảm tốc, số đỉnh vận tốc, jerk chuẩn hóa theo thời lượng và chiều dài, cùng tương quan pressure–speed.

Ở cấp task, lấy trung vị và IQR của các thống kê stroke. So sánh một phần ba đầu và cuối chuỗi stroke để ghi biến động tiến trình. Thêm thời lượng recording, tỷ lệ pen-up và số stroke. Ghép các task theo registry cố định để có vector participant. HiMEX-DG dùng các block nhỏ và classifier tabular trong thử nghiệm này.

Jerk rời rạc nhạy với sampling và nội suy. Phép nội suy 65 điểm là một quy ước độ phân giải của vector, và các đặc trưng thời lượng, chiều dài lẫn tốc độ gốc vẫn được ghi tại cấp stroke.
