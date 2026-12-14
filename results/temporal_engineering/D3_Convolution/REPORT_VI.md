# DiaGraMo · D3_Convolution

Cửa sổ rời dài 320 ms theo lưới 5 ms, lấy tối đa bốn cửa sổ theo tiến trình của mỗi task. Cửa sổ không đi qua đổi pen, khoảng sai clock hay gap >40 ms. Không nội suy cho đủ chiều dài khi đoạn quá ngắn. Transform aeon 1.1.0 fit trên những cửa sổ của Train. Chọn budget kernel và C logistic L2 theo pooled inner OOF. Gộp trung bình cửa sổ theo task và ba phần trong registry. A3 dùng 128 điểm cho toàn recording và được giữ làm đối chứng lịch sử.

| Mô hình | Macro-F1 | ROC-AUC |
| --- | ---: | ---: |
| T0 | 71.32% | 80.75% |
| T2 | 73.21% | 78.64% |
| Duration-aware | 75.79% | 82.30% |
| MultiRocket A3 progress | 66.69% | 70.17% |
| HYDRA A3 progress | 62.71% | 64.02% |
| MultiRocket | 66.50% | 72.96% |
| HYDRA | 60.96% | 64.16% |

Cohort 258 người và sáu fold lịch sử. Ngưỡng 0,5. CI bootstrap ghép cặp theo fold × nhãn với 5.000 mẫu, điều kiện trên dự đoán đã fit. Audit nguồn chỉ có phạm vi ở các nguồn có hai nhãn.

[Excel](D3_Convolution.xlsx) · [CI theo Temporal](vs_Temporal.csv) · [Source audit](Source_audit.csv) · [Error complementarity](Temporal_errors.csv) · [OOF](oof.png)
