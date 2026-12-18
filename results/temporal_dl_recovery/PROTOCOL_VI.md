# DiaGraMo · Temporal DL Recovery

Nhánh xuất phát từ `0424954`. Giữ 258 người, đủ 14 task, sáu outer fold và ba inner fold phân tầng trong từng outer Train. Chuẩn hóa theo Train của lần fit. Công thức dự đoán dùng BCEWithLogits và ngưỡng 0,5. Các phạm vi Train, validation và Test tách rời theo participant.

## Đối chứng

| Phần | Mô hình | Input |
| --- | --- | --- |
| Phase 1 | B0 Duration-aware lịch sử | T0 toàn bộ |
| Phase 1 | B1 Stroke Transformer lịch sử | T0 và T2 toàn bộ, chạy riêng |
| Phase 1 | B2 D5 full với recipe theo từng fold | T2 toàn bộ |
| Phase 2 | E1 D5 topology với recipe chung | T2 toàn bộ |
| Phase 2 | E3 tương tác window token trước pooling | T2 toàn bộ |
| Phase 2 | E4 khôi phục CNN 5/13/29, dilation, FFN và attention tương đối | T2 toàn bộ |
| Phase 2 | E5 thêm duration-aware pooling, thống kê và giữ 14 task cho cross-task attention | T2 toàn bộ |

E0 lấy dự đoán lịch sử D5 full tám epoch, đúng fold và đúng người. Kiến trúc và kết quả cũ lưu tại vị trí gốc. B0/B1 dùng AdamW, LR và weight decay 0,001, batch hiệu dụng 8, clip 1 và FP32 theo recipe gốc. B2 dùng recipe theo từng fold của D5. E1/E3/E4/E5 dùng recipe chung cho so sánh. E3–E5 giữ bốn token theo thứ tự để self-attention tương tác trước khi gộp. Context trong task là 32 stroke mỗi chunk. Block trao đổi summary giữa các chunk kề nhau trong cùng task, giữ ranh giới task. E5 kết hợp duration weighting với mean, max và độ lệch chuẩn stroke, đồng thời giữ 14 task embedding đến classification head.

## Huấn luyện và kiểm tra

Mốc nội bộ là 8/22/50/100/150 epoch. Phép fit inner chạy tối đa 150 epoch ban đầu, có minimum 50 và patience 25 theo BCE. Median của ba epoch được chọn từ inner được dùng để refit. Phase 2 còn có so sánh đối chứng tại đúng 50 epoch cùng recipe. Outer Test chỉ được dự đoán sau khi khóa quy tắc. Bootstrap ghép cặp theo fold × nhãn, 5.000 lần, phản ánh bất định có điều kiện trên các dự đoán đã fit của cohort đã nghiên cứu.

Chunking CNN phục vụ bộ nhớ và qua kiểm tra tương đương đầu ra. Context grouping giới hạn tương tác theo thiết kế. Tensor input mỗi epoch được kiểm đếm theo cache. AMP dùng cho D5 và kiến trúc sửa. Các dòng profiling ghi bộ nhớ CUDA cấp phát và dự trữ, mức dùng GPU và utilization ghi nhận từ nvidia-smi, throughput và optimizer step. Giới hạn phiên gọi pause ở ranh giới một bước optimizer. Checkpoint lưu model, optimizer, scheduler, AMP scaler, RNG, thứ tự đang chạy và offset. Micro-batch có thể giảm khi OOM hoặc thiếu headroom, với effective batch, input và kiến trúc giữ nguyên.

## Tái lập

```powershell
.venv/Scripts/python.exe scripts/temporal_dl_recovery/qa.py
powershell -ExecutionPolicy Bypass -File scripts/temporal_dl_recovery/run.ps1 -Commit
```

Chạy queue trong nhánh `study/temporal-dl-recovery`. Queue tiếp tục Phase 2 sau Phase 1. Khởi chạy lại cùng lệnh để đọc checkpoint. Tham số `-SessionMinutes` giới hạn độ dài một phiên làm việc, còn `-Epochs` hỗ trợ mở rộng ngân sách khi learning curve chưa hội tụ. Giữ cùng mã và split khi tiếp tục. OOF theo người, checkpoint, log và dữ liệu input nằm riêng trong `data/derived/temporal_dl_recovery`.

[InceptionTime](https://github.com/hfawaz/InceptionTime) · [Time Series Transformer](https://github.com/gzerveas/mvts_transformer)
