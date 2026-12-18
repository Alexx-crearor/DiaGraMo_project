# DiaGraMo · Kết quả Temporal Engineering Optimization

Hoàn tất các đối chứng và quy trình nested CV trên 258 người với sáu outer folds và ba inner folds. Ngưỡng quyết định là 0,5. Cấu hình được lựa chọn trong từng outer Train. Cùng cohort đã được dùng trong các nghiên cứu trước.

Điểm Macro-F1 Temporal cao nhất khi mô tả OOF là **75.79%** của **Duration-aware**. Baseline Kinematic lịch sử đạt **84,72%**.

| Phần | Phương pháp | Macro-F1 | ROC-AUC | Δ Macro-F1 so với T2 và CI95% |
| --- | --- | ---: | ---: | ---: |
| D1 | T0 | 71.32% | 80.75% | — |
| D1 | T2 | 73.21% | 78.64% | — |
| D1 | Duration-aware | 75.79% | 82.30% | — |
| D2 | Temporal tuned | 68.72% | 73.35% | -4.49 [-10.97, +2.08] |
| D3_Representation | Representation selected | 65.86% | 74.97% | -7.35 [-13.69, -1.06] |
| D3_Convolution | MultiRocket | 66.50% | 72.96% | -6.70 [-13.91, +0.22] |
| D4 | SSL inner-selected | 61.22% | 67.03% | -11.98 [-18.55, -5.26] |
| D5 | Scaling inner-selected | 59.27% | 62.62% | -13.93 [-20.52, -7.34] |
| D3_Convolution | HYDRA | 60.96% | 64.16% | -12.25 [-19.14, -5.37] |
| D5 | All windows matched | 52.15% | 57.42% | -21.06 [-27.90, -14.28] |
| D5 | All windows matched (8 epochs) | 53.99% | 60.83% | -19.22 [-26.35, -12.35] |

## Hội tụ và ngân sách

Phát lại đủ 18 checkpoint lịch sử. Sai lệch xác suất tuyệt đối lớn nhất là 1.1e-16. So sánh ba seed trên cùng development split ở epoch có BCE validation thấp nhất cho mỗi seed. Fixed LR BCE 0.649 (SD seed 0.017) · Warmup and cosine BCE 0.659 (SD seed 0.009). D1 ghi gradient trước clip và độ bão hòa clip. D2 hoàn tất 48 trial Optuna, trong đó 21 bị prune. So với T2, Temporal tuned sửa 37 quyết định sai và làm sai thêm 48, với 32 lỗi chung.

## Cửa sổ, pooling và SSL

Screen D3 thay độc lập độ dài cửa sổ, token count, stride, pooling, nhóm kênh và augmentation. Cấu hình chọn theo inner folds là without derivatives (2/6) · windows per task 12 (2/6) · without pressure (2/6). Các mẫu T2 dùng trong cửa sổ 128 mặc định chiếm trung vị 26.3% số mẫu mỗi task. Tỷ lệ này giới hạn khả năng suy rộng sang model dùng mọi cửa sổ. Các ridge probe dùng cùng split development để kiểm tra lượng thông tin giải mã được sau từng tầng.

Ở đối chứng convolution, chuyển từ nén toàn recording sang cửa sổ 320 ms cho Macro-F1 MultiRocket 66.69% → 66.50% · HYDRA 62.71% → 60.96%. Mỗi task đóng góp tối đa bốn cửa sổ trong phép thử này.

D4 chọn Masked fine-tune (5/6) · Contrastive fine-tune (1/6) trong sáu outer Train. Các đối chứng khóa trước trên toàn OOF gồm Scratch 65.50% · Masked frozen 48.90% · Masked fine-tune 61.52% · Contrastive frozen 49.61% · Contrastive fine-tune 63.87%. Chênh lệch của SSL inner-selected so với scratch là -4.28 điểm phần trăm với CI95% [-9.84, +1.38]. Ngân sách pretrain bốn epoch giới hạn kết luận đối với dữ liệu không nhãn lớn hơn và thời lượng pretrain dài hơn. Audit nguồn cho quy trình SSL inner-selected ghi id_city, n=122, AUC theo cặp trong nguồn 68.32% · id_school_ppp, n=41, AUC theo cặp trong nguồn 50.98%. Chỉ các nguồn có đủ hai lớp mới góp vào kiểm toán này.

## Information Bottleneck và GPU Scaling

Tensor lịch sử của T0, T2 và Duration-aware đều kết thúc ở 32 chiều mỗi người. D5 đối chiếu readout giữ đủ 14 task ở 448 chiều, thêm cross-task attention, tăng độ rộng lên 64/128 và thay số token/context ở cùng số tham số. BCE trung bình trên inner folds ở mốc 4 epoch gồm Pooled32 0.685 · CNN stride 2 0.685 · Window tokens 16 0.684 · Stroke tokens 4 0.683 · Context 12 strokes 0.684 · Hidden 64 heads 2 0.683 · Hidden 128 heads 2 0.695 · Flat14x32 0.691 · Cross-task + Flat14x32 0.682. Cấu hình có BCE thấp nhất ở mốc này là Window tokens 8 (0.681). Lựa chọn sau vòng finalist là Pooled32 (4/6) · Hidden 64 heads 4 (1/6) · Stroke tokens 4 (1/6).

Chênh lệch ghép cặp D5 cùng thiết kế huấn luyện và CI95% Panel12 matched so với Panel6 matched -2.26 điểm % [-6.46, +1.79] · All windows matched so với Panel6 matched -1.78 điểm % [-5.58, +1.97] · Panel6 matched (8 epochs) so với Panel6 matched +0.33 điểm % [-5.09, +5.74] · All windows matched (8 epochs) so với All windows matched +1.84 điểm % [-4.36, +8.11] · All windows matched (8 epochs) so với Panel6 matched (8 epochs) -0.28 điểm % [-5.80, +5.07] · Scaling inner-selected so với Pooled32 +6.60 điểm % [+3.75, +9.74]. Các fit full xử lý toàn bộ cửa sổ T2 kể cả phần cuối đoạn. Bộ đọc probe tốc độ vật lý từ vector cuối cho Pooled32 R² 0.522 (32 chiều) · Cross-task + Flat14x32 R² 0.357 (448 chiều) · All windows matched R² 0.646 (32 chiều). Probe đo tính giải mã được, còn Macro-F1 đo tổng quát hóa nhãn. Điểm probe tăng hoặc giảm có thể khác hướng Macro-F1 trên cùng contrast.

Ở 8 epoch, full tăng ROC-AUC +4.43 điểm phần trăm so với panel sáu cửa sổ, với CI95% [+0.08, +8.81]. Macro-F1 ở ngưỡng cố định 0,5 gần như giữ nguyên. Hai thước đo cho thấy ảnh hưởng khác nhau lên thứ hạng xác suất và quyết định cuối. Đây là một so sánh thăm dò trong nhiều contrast.

Pilot ghi 291.6 người/s và 91 MiB tensor đỉnh cho Panel6, 21.2 người/s và 294 MiB cho full. Backend SDPA của full là `aten::_scaled_dot_product_efficient_attention`. Với cửa sổ 256, thay cách thực thi convolution từ native sang unfold/GEMM giảm thời gian trung vị hai epoch đầu từ 22.84 xuống 0.85 giây và qua kiểm tra forward/gradient. Đối chiếu toàn cửa sổ có hai mốc cố định 4 và 8 epoch. Thiết lập hiện tại dùng GPU cục bộ. [Tensor lịch sử](D1/Historical_shapes.csv) · [Pilot](D5_Pilot/REPORT_VI.md)

## Grid và Clock

Tái fit Clock và Grid cho Δ Macro-F1 +1.89 điểm phần trăm với CI95% [-0.14, +4.25]. Đổi đầu vào trên cùng cây giữ nguyên quyết định. Các descriptor nhạy nhất theo tỷ lệ thay đổi tương đối chuẩn hóa trên 0,001 là Nonlinear/ordinal_entropy (30.33%) · Modulation/envelope_cv (7.25%) · Nonlinear/mobility (5.32%). Kết quả fit với phép thay block và làm tròn mô tả mức nhạy của model đã huấn luyện Grid 83.55% · Clock 85.45% · Grid + Clock ordinal and modulation 83.96% · Clock + Grid ordinal and modulation 84.36% · Grid + Clock Nonlinear 83.55% · Grid + Clock Modulation 84.66% · Grid rounded 10 digits 83.96% · Clock rounded 10 digits 84.31%. Bằng chứng này áp dụng cho LightGBM A2 và thiếu kiểm chứng trên cohort mới.

## Kết luận

Các đối chứng cho thấy giới hạn runtime có thể giảm bằng cách thực thi convolution và dùng AMP với SDPA. Ở ngân sách D5, giữ thêm token hoặc tăng chiều ẩn đã cải thiện quy trình lựa chọn so với Pooled32, nhưng mốc toàn cửa sổ và các readout rộng chưa cho thấy lợi thế Macro-F1 so với Duration-aware lịch sử. Khoảng cách train–validation và độ nhạy giữa seed, cùng hạn chế hỗ trợ nhãn theo nguồn, vẫn giới hạn khả năng quy mức điểm hiện tại về một nguyên nhân duy nhất. Phạm vi thực nghiệm là GPU cục bộ và cohort Czech hiện có.

[D1](D1/REPORT_VI.md) · [D2](D2/REPORT_VI.md) · [D3 Temporal](D3_Representation/REPORT_VI.md) · [D3 MultiRocket/HYDRA](D3_Convolution/REPORT_VI.md) · [D4 SSL](D4/REPORT_VI.md) · [D5 Bottleneck và GPU Scaling](D5/REPORT_VI.md) · [Grid–Clock](Grid_Clock/REPORT_VI.md) · [Grid–Clock refit](Grid_Clock_Refit/REPORT_VI.md) · [Protocol](PROTOCOL_VI.md)
