# P2 · Hình học theo task

Tách stroke khi trạng thái bút đổi hoặc khi khoảng thời gian dưới 0,1 ms hay trên 40 ms theo quy ước thời gian dữ liệu. Giữ stroke tiếp xúc có ít nhất năm mẫu. Nội suy lên 65 điểm theo thời gian hoặc độ dài cung của từng stroke. Trừ tâm và chia theo RMS bán kính khi tính hình dạng. Khoảng thời gian, thang vật lý và tải vận động có thể được bổ sung từ Kinematic hoặc Hierarchical theo ablation.

- **Spiral.** Fit tâm tròn bằng bình phương tối thiểu, khai triển góc cực và fit bán kính theo góc. Đo độ dốc, RMS sai lệch radial, độ quay và phân bố bán kính.
- **Loops, Sawtooth, Rainbow.** Dùng trục chính của stroke, đếm đỉnh/đáy, đo khoảng cách giữa các cực trị và mức lệch đối xứng biên độ. Tính sai lệch so với mẫu sinusoid cho họ loop, sóng tam giác cho saw và cung lặp cho rainbow. Fit biên độ và offset của mẫu trên stroke đang xét.
- **RCFT, dictation và copy.** Dùng hình bao và độ cong chung. Các task này thiếu mẫu hình học đơn nhất tương ứng từng nét.

Gộp độ lệch và độ nhất quán giữa stroke bằng trung vị và IQR theo task. Giữ số stroke hợp lệ để phân biệt task thiếu stroke đủ điều kiện, khi các thống kê tương ứng được điền 0. Tất cả phép dựng hình ở bước này chỉ dùng recording của người đang được xử lý. Lựa chọn đặc trưng và đóng băng ngưỡng diễn ra trong CV.
