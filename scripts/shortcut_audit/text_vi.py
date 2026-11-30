"""Vietnamese seminar report with bounded, non-causal interpretation."""
import json
import pandas as pd
from .core import OUT


def write_report(status):
    metrics=pd.read_csv(OUT/'MODEL_METRICS.csv');paired=pd.read_csv(OUT/'PAIRED_COMPARISON.csv')
    table='| Model | Features | Accuracy | Macro-F1 | AUC | Balanced Accuracy | Delta F1 | CI95% | Status |\n|---|---:|---:|---:|---:|---:|---:|---|---|\n'
    for r in metrics.itertuples():
        contrast=paired[paired.model==r.model]
        fmt=lambda v:'—' if pd.isna(v) else f'{v:.6f}'
        delta='0 (reference)' if r.model=='M0' else fmt(contrast.iloc[0].delta_f1_macro)
        ci='Reference' if r.model=='M0' else 'NOT_COMPUTED' if pd.isna(contrast.iloc[0].ci95_low) else f'[{contrast.iloc[0].ci95_low:.6f}; {contrast.iloc[0].ci95_high:.6f}]'
        table+=f'| {r.model} | {r.features} | {fmt(r.accuracy)} | {fmt(r.f1_macro)} | {fmt(r.auc)} | {fmt(r.balanced_accuracy)} | {delta} | {ci} | {r.status} |\n'
    identity=OUT/'IDENTITY_EXTRACTION_VALIDATION.json'
    identity_text='M3 identity chưa hoàn tất; không diễn giải kết quả chưa chạy.'
    if identity.exists():
        d=json.loads(identity.read_text(encoding='utf8'))
        identity_text=f"Identity extraction trên {d['participants']} người/{d['recordings']} recordings khớp cache: exact={d['bitwise_equal']}, max absolute error={d['max_absolute_difference']}; rtol1e-6/atol1e-6. Toàn bộ identity pass hoàn tất trước spatial normalization."
    report=f'''# Shortcut Audit M1–M3 — kết quả seminar

Trạng thái: **{status['overall_status']}**. Cùng258participants, target `group` (115/143),14tasks×74features, giữ đúng six-fold participant assignments và seed42. Đây là ablation/sensitivity audit trên cohort đã inspected, không phải clinical hoặc source-independent validation.

{table}

M0 reuse protected OOF, không refit. M1 chỉ dùng đúng tám cột whitelist có sẵn từ audit gốc; participant summaries là trung bình theo recording. `median_dt_positive` lấy median Δt>0 từng recording; duplicate fraction là Δt=0; invalid fraction là Δt ngoài[1e-4,1]; large-gap fraction là Δt>1, theo source time scale/code audit hiện tại. Minimum observed step là min positive difference giữa các unique values, không tự đồng nhất với calibrated device resolution. Không có ID, city/school, group hoặc metadata nguồn trực tiếp trong X.

M2 lấy chính xác350columns qua mapping của velocity,acceleration,jerk,peaks,lifts,curvature (25/task×14); không chọn theo SHAP/Test. M3 dùng nguyên per-sample unresampled recording arrays trong merged JSON theo `scripts/prepare.py`, cùng đường dữ liệu đã tạo cache baseline. Không thay bằng SVC export khác hoặc chuẩn hóa vector1036features. Trừ x/y đầu recording, chia chung bởi max(RMS bán kính tính từ toàn bộ recording gốc,1e-12) trước extractor timestamp filtering; giữ nguyên time,pen_status,pressure,azimuth,tilt. {identity_text}

M1/M2/M3 dùng cùng `build_pipeline` gốc: Train-median imputer → Train-variance filter → Train-standardization → LightGBM200trees,num_leaves15,lr0,05,min_child_samples20,seed42,n_jobs4. Không reducer/search/early stopping/threshold tuning. Feature dimensions trong bảng là input; số sau Train-only filtering có ở từng `M*_FOLD_VALIDATION.csv`. Ngưỡng giữ estimator.predict, kiểm tra khớp p>0,5. Không khác biệt classifier/preprocessing recipe so với baseline; khác biệt dự kiến chỉ là input representation.

CI là percentile từ2.000 IID paired participant bootstrap seed42: cùng resampled indices cho mọi contrast M1–M3−M0, giữ nguyên fitted OOF. Không bao gồm training/model-selection/source-cluster uncertainty. `FOLD_METRICS.csv` chứa từng fold; `MODEL_METRICS.csv` có pooled và fold mean±SD (SD không phải CI). Không báo partial OOF như kết quả toàn cohort.

## Tối đa năm nhận xét

1. Kết quả quan sát được là các số trong bảng; hướng và bất định của chênh lệch phải đọc cùng `PAIRED_COMPARISON.csv`, không chọn cấu hình lại sau scoring.
2. M1 đo khả năng dự đoán từ quality/acquisition proxies. Nếu cao, điều đó phù hợp với giả thuyết shortcut nhưng chưa chứng minh các proxies hoàn toàn không chứa thông tin vận động hoặc mô hình gốc dùng nguồn theo quan hệ nhân quả.
3. M2 là ablation nhóm features. Giữ hiệu năng không chứng minh source-invariance; giảm hiệu năng cũng không định lượng riêng phần thông tin motor đã mất.
4. M3 là sensitivity với offset/scale. Hiệu năng thay đổi có thể phản ánh cả acquisition và thông tin liên quan đến hành vi viết; normalization không được giả định bảo toàn mọi tín hiệu bệnh lý, và các ngưỡng số học cố định trong extractor vẫn giữ nguyên.
5. Source–label confounding và researcher-selection history còn nguyên. Không có kết luận đã loại bỏ confounding, phát hiện biomarker hay causal device effect từ các so sánh này.

## Runtime, riêng tư và tái lập

CPU only,4threads,không GPU. Thời gian fit từngfold ở `M*_FOLD_VALIDATION.csv`; extraction/runtime/seed/config/status thực ở `RUN_STATUS.json`. Private OOF, fit-ID provenance, checkpoint content-addressed và recording identity caches chỉ ở Git-ignored `data/shortcut_audit_overnight/`. Public outputs chỉ aggregate/features/protocol; nguồn cũ không bị sửa. Excel tùy chọn: **{status['optional_excel']['status']}** — {status['optional_excel'].get('reason','validated static CSV export')}.

```powershell
.venv/Scripts/python.exe -X utf8 -B scripts/shortcut_audit/run.py --max-hours 5
.venv/Scripts/python.exe -m pytest tests/shortcut_audit tests/test_baseline.py -q
```

Chạy lại kiểm tra config/source/cache/checkpoint hash và replay completed folds, không refit fold đã hoàn tất. Nếu source/code/config thay đổi, entrypoint từ chối resume dưới recipe cũ. Source input và model gốc được hash-check sau chạy; test/validation trong JSON. Không push/merge tự động. Hai hình PNG kèmSVG/PDF trong `figures/`, tái tạo trực tiếp từ CSV; script ở `scripts/shortcut_audit/figures/gen_fig_shortcut.py`.
'''
    (OUT/'REPORT_VI.md').write_text(report,encoding='utf8')
