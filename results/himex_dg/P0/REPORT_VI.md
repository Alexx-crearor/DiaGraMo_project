# P0 · Dataset audit và baseline

Đã tái lập 258 dự đoán Kinematic LightGBM với sai số tối đa 10⁻¹². Macro-F1 84.72%, Accuracy 84.88%, ROC-AUC 90.69%. Có 19 false positives và 20 false negatives. Cohort có 115/143 người theo nhãn `group`, 14 task đủ ở mọi người và sáu fold 43 người. Baseline này dùng cấu hình lịch sử cố định. Các phase chọn mô hình sẽ dùng inner CV.

Bảng đối chiếu kiểm tra chồng lấp lỗi với T2 và motor-aware lịch sử trên cùng ID, lớp và fold. OOF và danh sách ca sai được lưu local. CI ghép cặp dùng 5.000 lần bootstrap theo fold × nhãn và điều kiện trên các mô hình đã fit.

Đối chứng city/site chỉ phục vụ kiểm toán. [Bảng theo nguồn](Source_controls.csv) ghi điểm source-only và kết quả LightGBM trong phần dữ liệu có overlap. [Permutation có điều kiện đã chạy cho chính baseline này](../../motor_representation_confounds/PERMUTATION_SUMMARY.csv). Thiếu overlap giới hạn diễn giải theo nguồn.

[Bảng Excel](P0.xlsx) · [Task registry](Task_registry.csv) · [Bảng lỗi](Error_complementarity.csv) · [Biểu đồ](oof_errors.png)
