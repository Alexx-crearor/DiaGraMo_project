# DiaGraMo · D5

Ablation D5 giữ cố định active batch, optimizer, số epoch và participant splits cho từng so sánh. Tất cả cấu hình screen trên ba inner folds. Giữ Pooled32 và hai ứng viên BCE thấp nhất cho lượt chạy đủ ngân sách trên cả ba inner folds. Tăng window/stroke token và context giữ nguyên số trọng số học được ở cùng chiều ẩn. Các đối chiếu head/dim báo số tham số. Flat giữ đủ 14 task embeddings. Cross-task mới chỉ thêm attention giữa 14 embedding trước flat. Đối chiếu coverage dùng 6, 12 hoặc toàn bộ cửa sổ T2, cùng kiến trúc và chấm ở mốc 4 epoch. Nhánh 6 và full còn có mốc 8 epoch từ cùng trajectory. Hai checkpoint chỉ được đọc để chấm Test sau toàn bộ fit. Mọi epoch full kiểm tra số mẫu và cửa sổ khớp cache. GPU pilot đo FP32, AMP, gradient checkpoint và ghi backend SDPA thực chạy, không dựa trên metric Test. Layer probes dự đoán các đại lượng vật lý trong đơn vị nguồn suy từ cache T2. Probe dùng người Train và validation tách rời. [GPU scaling](gpu_scaling.png) · [So sánh ghép cặp](Matched_comparisons.csv) · [PyTorch SDPA](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html) · [AMP](https://docs.pytorch.org/docs/stable/notes/amp_examples.html)

| Mô hình | Macro-F1 | ROC-AUC |
| --- | ---: | ---: |
| T0 | 71.32% | 80.75% |
| T2 | 73.21% | 78.64% |
| Duration-aware | 75.79% | 82.30% |
| Pooled32 | 52.67% | 57.78% |
| Scaling inner-selected | 59.27% | 62.62% |
| Panel6 matched (8 epochs) | 54.26% | 56.40% |
| Panel6 matched | 53.93% | 55.54% |
| Panel12 matched | 51.66% | 56.43% |
| All windows matched (8 epochs) | 53.99% | 60.83% |
| All windows matched | 52.15% | 57.42% |

Cohort 258 người và sáu fold lịch sử. Ngưỡng 0,5. CI bootstrap ghép cặp theo fold × nhãn với 5.000 mẫu, điều kiện trên dự đoán đã fit. Audit nguồn chỉ có phạm vi ở các nguồn có hai nhãn.

[Excel](D5.xlsx) · [CI theo Temporal](vs_Temporal.csv) · [Source audit](Source_audit.csv) · [Error complementarity](Temporal_errors.csv) · [OOF](oof.png)
