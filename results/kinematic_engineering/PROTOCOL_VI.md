# DiaGraMo · Engineering-first optimization

Nhánh `study/kinematic-engineering-optimization` xuất phát từ `b73a6e7` sau P4-R. Toàn bộ nghiên cứu HiMEX-DG giữ nguyên. Giữ 258 người, 115/143 theo nhãn `group`, và sáu outer fold của repository. Dùng 3 inner fold phân tầng trong outer Train, seed `420 + outer_fold`. Ngưỡng 0,5 được khóa. Mốc Kinematic + LightGBM lịch sử là Macro-F1 OOF 84,72%.

| Phase | Câu hỏi | Báo cáo |
| --- | --- | --- |
| E0 | Tách lỗi tổng quát hóa, lịch boosting, độ nhạy seed và preprocessing | [E0](E0/REPORT_VI.md) |
| E1 | So sánh họ thuật toán trên đủ 1.036 cột, ngân sách 12 trial mỗi họ mỗi outer fold | [E1](E1/REPORT_VI.md) |
| E2 | Đo tác động nhóm đặc trưng, redundancy, lựa chọn lặp lại và liên hệ nguồn | [E2](E2/REPORT_VI.md) |
| E3 | So sánh expert theo task/nhóm và task stacking với early fusion | [E3](E3/REPORT_VI.md) |
| E4 | Đánh giá hiệu chuẩn và các phương pháp fusion với Kinematic lịch sử làm expert cố định | [E4](E4/REPORT_VI.md) |

Preprocessing, chọn đặc trưng và meta-model chỉ fit trong Train thích hợp. Source city/site được dùng để mô tả dữ liệu và chấm sức phân biệt trong nguồn có overlap. Chuỗi E0–E4 dùng lại cohort và các fold từng được phân tích. Các thứ hạng mô tả trên outer OOF cần được kiểm tra ở một cohort độc lập. Paired bootstrap phân tầng fold × nhãn, 5.000 lần, giữ các mô hình đã fit cố định.

## Tái lập và resume

Dùng `.venv` của repository cùng cache Kinematic và HiMEX-DG P2/P3. Cài bổ sung Optuna và dependencies vào thư mục local, giữ các phiên bản nghiên cứu gốc. Các checkpoint theo fold, SQLite Optuna, cache expert và dự đoán theo người nằm trong `data/derived/kinematic_engineering/`. Các bảng CSV và Excel công bố chỉ chứa dữ liệu tổng hợp.

```powershell
.venv\Scripts\python.exe -m pip install --target data/derived/kinematic_engineering/deps --no-deps -r scripts/kinematic_engineering/requirements-extra.txt
powershell -ExecutionPolicy Bypass -File scripts/kinematic_engineering/run.ps1
```

Dùng `-Start E1` hoặc phase tương ứng để tiếp tục. Runner lưu log riêng theo lần chạy. Optuna tái sử dụng các trial đã hoàn tất trong ngân sách, và các phase tái sử dụng OOF checkpoint theo fold. [API Optuna](https://optuna.readthedocs.io/en/v4.5.0/reference/generated/optuna.study.Study.html)

Xuất lại phần liên hệ nguồn theo từng cột và tương quan trên Train của E2 bằng `.venv\Scripts\python.exe scripts/kinematic_engineering/feature_details.py`. Lệnh này đọc feature matrix và split đã khóa.
