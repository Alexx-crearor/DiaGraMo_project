# E0 · Chẩn đoán Kinematic LightGBM

Tái lập baseline trên 258 người và sáu fold. Xác suất OOF khớp lịch sử trong dung sai 10⁻¹². Macro-F1 OOF 84.72%. Trung bình qua fold, Macro-F1 Train 100.00% và Test 84.70%. Train fit sát. Chênh lệch Train–Test cho thấy rủi ro tổng quát hóa, còn mức dư thông tin đầu vào chưa xác định được từ CV nội bộ.

Qua 18 inner validation split, BCE trung bình thấp nhất ở cây 95 (0.468) và tại cây 200 là 0.511. Đây là chẩn đoán theo lịch cố định 200 cây. Đường cỡ mẫu ghi Macro-F1 validation từ 35.66% ở 25% Train lên 77.72% ở 100% Train. Ba seed thay thế giữ nguyên split và cấu hình. [Độ ổn định theo seed](Seed_stability.csv)

Bảng phân phối đặc trưng là mô tả toàn cohort. Bảng preprocessing kiểm tra số cột giữ lại và dịch chuyển Train–Test theo từng fold. Có 39 ca sai OOF, trong đó 19 false positive và 20 false negative. Danh sách theo người lưu local.

[Excel](E0.xlsx) · [Đường học](learning.png) · [Train và Test](Train_test.csv) · [Kiểm tra nguồn](Source_audit.csv)
