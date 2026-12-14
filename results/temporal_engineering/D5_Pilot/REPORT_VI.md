# DiaGraMo · Pilot Information Bottleneck và GPU Scaling

Thiết bị Quadro T1000. Cấu hình thực thi panel {'amp': True, 'checkpoint': False, 'micro': 8, 'gemm': False}, full {'amp': True, 'checkpoint': False, 'micro': 1, 'gemm': False}. Thời gian ước lượng một epoch full trên 215 người là 10.7 giây. Ước lượng dựa trên throughput của 24 người inner Train trải theo độ dài recording, gồm cả người dài nhất. Đo đỉnh bộ nhớ cấp phát và dự trữ cùng backend SDPA thực chạy. Pilot chỉ dùng để chọn cách thực thi. Các tensor shape lấy trên ba kích cỡ recording inner Train.

[Excel](D5_Pilot.xlsx) · [GPU](GPU_pilot.csv) · [Tensor shapes](Tensor_shapes.csv)
