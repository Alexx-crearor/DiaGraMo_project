# Shortcut Audit M1–M3 — kết quả seminar

Trạng thái: **COMPLETE**. Cùng258participants, target `group` (115/143),14tasks×74features, giữ đúng six-fold participant assignments và seed42. Đây là ablation/sensitivity audit trên cohort đã inspected, không phải clinical hoặc source-independent validation.

| Model | Features | Accuracy | Macro-F1 | AUC | Balanced Accuracy | Delta F1 | CI95% | Status |
|---|---:|---:|---:|---:|---:|---:|---|---|
| M0 | 1036 | 0.848837 | 0.847163 | 0.906902 | 0.847461 | 0 (reference) | Reference | REUSED |
| M1 | 8 | 0.736434 | 0.729943 | 0.791031 | 0.728185 | -0.117221 | [-0.179709; -0.051995] | COMPLETE |
| M2 | 350 | 0.709302 | 0.706547 | 0.784433 | 0.707115 | -0.140616 | [-0.196934; -0.088883] | COMPLETE |
| M3 | 1036 | 0.817829 | 0.814800 | 0.892733 | 0.813530 | -0.032364 | [-0.080363; 0.015015] | COMPLETE |


M0 reuse protected OOF, không refit. M1 chỉ dùng đúng tám cột whitelist có sẵn từ audit gốc; participant summaries là trung bình theo recording. `median_dt_positive` lấy median Δt>0 từng recording; duplicate fraction là Δt=0; invalid fraction là Δt ngoài[1e-4,1]; large-gap fraction là Δt>1, theo source time scale/code audit hiện tại. Minimum observed step là min positive difference giữa các unique values, không tự đồng nhất với calibrated device resolution. Không có ID, city/school, group hoặc metadata nguồn trực tiếp trong X.

M2 lấy chính xác350columns qua mapping của velocity,acceleration,jerk,peaks,lifts,curvature (25/task×14); không chọn theo SHAP/Test. M3 dùng nguyên per-sample unresampled recording arrays trong merged JSON theo `scripts/prepare.py`, cùng đường dữ liệu đã tạo cache baseline. Không thay bằng SVC export khác hoặc chuẩn hóa vector1036features. Trừ x/y đầu recording, chia chung bởi max(RMS bán kính tính từ toàn bộ recording gốc,1e-12) trước extractor timestamp filtering; giữ nguyên time,pen_status,pressure,azimuth,tilt. Identity extraction trên 258 người/3612 recordings khớp cache: exact=True, max absolute error=0.0; rtol1e-6/atol1e-6. Toàn bộ identity pass hoàn tất trước spatial normalization.

M1/M2/M3 dùng cùng `build_pipeline` gốc: Train-median imputer → Train-variance filter → Train-standardization → LightGBM200trees,num_leaves15,lr0,05,min_child_samples20,seed42,n_jobs4. Không reducer/search/early stopping/threshold tuning. Feature dimensions trong bảng là input; số sau Train-only filtering có ở từng `M*_FOLD_VALIDATION.csv`. Ngưỡng giữ estimator.predict, kiểm tra khớp p>0,5. Không khác biệt classifier/preprocessing recipe so với baseline; khác biệt dự kiến chỉ là input representation.

CI là percentile từ2.000 IID paired participant bootstrap seed42: cùng resampled indices cho mọi contrast M1–M3−M0, giữ nguyên fitted OOF. Không bao gồm training/model-selection/source-cluster uncertainty. `FOLD_METRICS.csv` chứa từng fold; `MODEL_METRICS.csv` có pooled và fold mean±SD (SD không phải CI). Không báo partial OOF như kết quả toàn cohort.

## Tối đa năm nhận xét

1. Kết quả quan sát được là các số trong bảng; hướng và bất định của chênh lệch phải đọc cùng `PAIRED_COMPARISON.csv`, không chọn cấu hình lại sau scoring.
2. M1 đo khả năng dự đoán từ quality/acquisition proxies. Nếu cao, điều đó phù hợp với giả thuyết shortcut nhưng chưa chứng minh các proxies hoàn toàn không chứa thông tin vận động hoặc mô hình gốc dùng nguồn theo quan hệ nhân quả.
3. M2 là ablation nhóm features. Giữ hiệu năng không chứng minh source-invariance; giảm hiệu năng cũng không định lượng riêng phần thông tin motor đã mất.
4. M3 là sensitivity với offset/scale. Hiệu năng thay đổi có thể phản ánh cả acquisition và thông tin liên quan đến hành vi viết; normalization không được giả định bảo toàn mọi tín hiệu bệnh lý, và các ngưỡng số học cố định trong extractor vẫn giữ nguyên.
5. Source–label confounding và researcher-selection history còn nguyên. Không có kết luận đã loại bỏ confounding, phát hiện biomarker hay causal device effect từ các so sánh này.

## Runtime, riêng tư và tái lập

CPU only,4threads,không GPU. Thời gian fit từngfold ở `M*_FOLD_VALIDATION.csv`; extraction/runtime/seed/config/status thực ở `RUN_STATUS.json`. Private OOF, fit-ID provenance, checkpoint content-addressed và recording identity caches chỉ ở Git-ignored `data/shortcut_audit_overnight/`. Public outputs chỉ aggregate/features/protocol; nguồn cũ không bị sửa. Excel tùy chọn: **SKIPPED** — openpyxl not installed; optional export; no dependencies changed; CSV tables remain importable into Google Sheets.

```powershell
.venv/Scripts/python.exe -X utf8 -B scripts/shortcut_audit/run.py --max-hours 5
.venv/Scripts/python.exe -m pytest tests/shortcut_audit tests/test_baseline.py -q
```

Chạy lại kiểm tra config/source/cache/checkpoint hash và replay completed folds, không refit fold đã hoàn tất. Nếu source/code/config thay đổi, entrypoint từ chối resume dưới recipe cũ. Source input và model gốc được hash-check sau chạy; test/validation trong JSON. Không push/merge tự động. Hai hình PNG kèmSVG/PDF trong `figures/`, tái tạo trực tiếp từ CSV; script ở `scripts/shortcut_audit/figures/gen_fig_shortcut.py`.
