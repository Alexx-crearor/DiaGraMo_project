# DiaGraMo · Kết quả Engineering-first Optimization

Giữ **Kinematic + LightGBM lịch sử** làm baseline chính. Xác suất OOF đã được tái lập trong dung sai 10⁻¹² trên 258 người. Macro-F1 84,72%, Accuracy 84,88% và ROC-AUC 90,69%. Cấu hình này có Macro-F1 OOF cao nhất trong phạm vi E0–E4. Các khoảng tin cậy ghép cặp dưới đây điều kiện trên những mô hình đã fit và sáu fold nội bộ đã được nghiên cứu trước.

| Phase | Phép đối chiếu | Macro-F1 OOF |
| --- | --- | ---: |
| E0 | LightGBM lịch sử | 84,72% |
| E1 | XGBoost đã chỉnh bằng inner CV, cao nhất trong các họ được chỉnh | 84,63% |
| E1 | Chọn cả họ mô hình qua inner CV | 83,84% |
| E2 | Bỏ lifts, cao nhất trong các ablation | 83,47% |
| E2 | Correlation pruning, cao nhất trong các selector | 82,33% |
| E3 | Task stacking | 79,19% |
| E4 | Hiệu chuẩn Platt chỉ Kinematic | 84,69% |
| E4 | Constrained weighting, cao nhất trong các fusion nhiều expert | 83,53% |

**E0.** Trung bình Macro-F1 Train 100%, Test 84,70%. BCE inner validation trung bình thấp nhất ở cây 95 (0,468) rồi lên 0,511 ở cây 200. Chênh lệch phù hợp với overfitting về cuối lịch boosting trên thiết kế hiện tại. Thay seed huấn luyện thành 7, 17 hoặc 97 giữ nguyên dự đoán khi split và cấu hình cố định. Đường cỡ mẫu cải thiện theo lượng Train, song phân tích này chưa tách được thiếu thông tin vận động khỏi cách tuyển mẫu và giới hạn tổng quát hóa theo nguồn. [Chẩn đoán E0](E0/REPORT_VI.md)

**E1.** Hoàn tất 216 trial, 12 cho mỗi họ và outer fold, gồm cấu hình tham chiếu ở slot đầu. XGBoost chênh −0,08 điểm % Macro-F1 (CI95% [−3,63; +3,46]); quy trình chọn họ qua inner CV chênh −0,87 điểm % (CI95% [−4,49; +2,73]). Ba trial dở khi phiên chạy bị ngắt được đánh dấu thất bại rồi khôi phục đúng slot. Các trial đã hoàn thành được giữ lại. [Thử nghiệm E1](E1/Trials.csv) · [CI E1](E1/Paired_CI.csv)

**E2.** Correlation pruning, mRMR xấp xỉ bằng tương quan và stability selection lần lượt đạt 82,33%, 78,82% và 77,66%. Kiểm tra nguồn ghi nhận Group 0 chỉ có một city đủ hỗ trợ, còn phân tích theo site có tám nguồn với ít nhất năm người. Các bảng eta² và độ dư thừa định vị đặc trưng cần kiểm tra sâu hơn. Chúng phục vụ audit. [Báo cáo E2](E2/REPORT_VI.md) · [Đặc trưng và nguồn](E2/Feature_source_eta.csv)

**E3.** Trong các nhóm task, Writing đạt 78,51%; trong các task đơn, copy đạt 75,68%. Task stacking đạt 79,19% so với 84,72% của early fusion. Điều này ưu tiên tiếp tục dùng biểu diễn toàn task cho baseline hiện tại. [Báo cáo E3](E3/REPORT_VI.md)

**E4.** Platt chỉ Kinematic giữ Macro-F1 gần nguyên (84,69%) và giảm log loss từ 0,4065 xuống 0,3906 trên OOF. Constrained weighting đạt 83,53%, giảm 1,19 điểm % (CI95% [−4,53; +1,99]); ROC-AUC tăng 0,17 điểm % (CI95% [−1,76; +2,16]). Confidence-aware fusion đạt 83,12% và full regularized stack đạt 81,17%. Kinematic là expert cố định trong mọi phương án E4, còn trọng số được học trong Train và có thể giảm phần đóng góp của expert global. [Báo cáo E4](E4/REPORT_VI.md) · [Trọng số](E4/Weights.csv)

[Quy trình và tái lập](PROTOCOL_VI.md) · [Excel E0](E0/E0.xlsx) · [Excel E1](E1/E1.xlsx) · [Excel E2](E2/E2.xlsx) · [Excel E3](E3/E3.xlsx) · [Excel E4](E4/E4.xlsx)
