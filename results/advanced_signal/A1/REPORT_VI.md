# A1 · Advanced signal processing

100 trial mỗi họ và mỗi outer fold, tổng 1.800. Slot 0 là cấu hình lịch sử hoặc tham chiếu E1. Sáu slot sau khảo sát trực tiếp 50/70/90/110/130/150 cây. Early stopping dùng 20% bên trong inner Train, refit inner Train đầy đủ rồi mới chấm validation. Outer refit dùng trung vị số cây dừng của trial được chọn. LGBM và XGBoost thử L1/L2, subsampling và min split gain. CatBoost dùng L2, lấy mẫu hàng/cột và random strength; API cây đối xứng của CatBoost không cung cấp cùng tham số L1 hoặc min split gain.

| Phương pháp | Macro-F1 | ROC-AUC | Accuracy | Δ F1, CI95% (điểm %) |
| --- | ---: | ---: | ---: | ---: |
| Historical | 84.72% | 90.69% | 84.88% | +0.00 [+0.00, +0.00] |
| LightGBM | 83.40% | 89.30% | 83.72% | -1.32 [-5.38, +2.71] |
| XGBoost | 83.43% | 88.95% | 83.72% | -1.28 [-4.94, +2.27] |
| CatBoost | 81.73% | 88.36% | 82.17% | -2.98 [-7.18, +1.06] |
| Inner-selected | 82.61% | 89.11% | 82.95% | -2.11 [-6.07, +1.82] |

Chấm trên 258 người, sáu outer fold đã khóa. CI bootstrap ghép cặp theo fold × nhãn, 5.000 lần, điều kiện trên dự đoán đã fit. Các xếp hạng theo outer OOF dùng để mô tả. City/site chỉ dùng cho kiểm toán.

[Excel](A1.xlsx) · [CI](Paired_CI.csv) · [Nguồn](Source_audit.csv) · [Biểu đồ](oof.png)
