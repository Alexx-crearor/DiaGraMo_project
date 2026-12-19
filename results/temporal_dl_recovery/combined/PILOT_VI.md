# DiaGraMo · GPU pilot cho lượt kết hợp

Cả ba cấu hình đã qua một lần cập nhật trên một participant inner Train có 446.861 điểm hợp lệ. Mỗi cấu hình xử lý đủ số điểm. Thời gian dưới đây là cho lượt cập nhật pilot, chưa phải thời gian một epoch.

| Mức | Precision | Tham số | CUDA cấp phát đỉnh | CUDA dự trữ đỉnh | Thời gian |
| --- | --- | ---: | ---: | ---: | ---: |
| V3-Small | AMP | 431.071 | 315 MiB | 506 MiB | 1,01 s |
| V3-Base | AMP | 2.112.445 | 341 MiB | 648 MiB | 3,33 s |
| V3-Large | FP32 | 9.901.735 | 1.028 MiB | 1.498 MiB | 4,69 s |

V3-Large tạo kết quả không hữu hạn khi kiểm tra AMP. Phép thử FP32 qua kiểm tra forward/backward, giữ nguyên 256 chiều, sáu Transformer layers và context 128. Cả ba mức được xếp vào hàng đợi cùng giao thức.

[Profiling chi tiết](PROFILE.json) · [Cấu hình](CONFIG.json) · [Giao thức](../COMBINED_PROTOCOL_VI.md)
