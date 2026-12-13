"""Aggregate plots and phase reports. Individual predictions stay local."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from common import OUT

DETAIL = {
    'P1': 'Bảy họ mô hình được đánh giá riêng. Mỗi outer fold có thêm một lựa chọn giữa các họ dựa trên inner CV. Các foundation model dùng checkpoint công khai và phân tích local.',
    'P2': 'Biểu diễn hình học được xây riêng theo họ task. So sánh Kinematic với Geometry theo thời gian vật lý, theo độ dài cung, và các tổ hợp tương ứng.',
    'P3': 'Biểu diễn gộp theo điểm, pha gia tốc/giảm tốc, stroke, task và participant. So sánh biểu diễn motor với Kinematic và Geometry. Mô hình phân loại vẫn dạng tabular.',
    'P4': 'Ablation gồm mọi tập con khác rỗng của Kinematic, Geometry, Hierarchical và Cross-task. Reference ridge fit trên Group 0 trong từng tập Train. Cross-fitting tạo residual cho Train; reference fit trên toàn bộ Train phù hợp tạo residual cho tập đánh giá.',
}


def report(phase, sheets):
    out = OUT/phase
    result = sheets['OOF'].sort_values('f1_macro')
    fig, ax = plt.subplots(figsize=(8, max(3.5,.34*len(result)+1.4)), layout='constrained')
    ax.barh(result.model,100*result.f1_macro,color=['#a8552d' if key=='inner_selected' else '#246682' for key in result.model])
    ax.axvline(84.7163,color='#343a40',linestyle='--',label='Historical LightGBM')
    ax.axvline(90,color='#387150',linestyle=':',label='Research target')
    ax.set(xlim=(0,100),xlabel='Pooled OOF macro-F1 (%)')
    ax.legend(loc='lower right')
    fig.savefig(out/'macro_f1.png',dpi=170)
    plt.close(fig)
    rows = ['| Mô hình | Macro-F1 | Accuracy | ROC-AUC | Sensitivity | Specificity | Balanced accuracy |',
            '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for r in result.iloc[::-1].itertuples():
        rows.append('| ' + ' | '.join([r.model, *(f'{getattr(r,k):.2%}' for k in ['f1_macro','accuracy','auc','sensitivity','specificity','balanced_accuracy'])]) + ' |')
    chosen=sheets['Selections'].query('model == "inner_selected"')
    configurations=', '.join(f'{a}/{b} ({n}/6)' for (a,b),n in chosen.groupby(['rep','classifier']).size().items())
    ci=sheets['Paired_CI'].query('model == "inner_selected" and metric == "f1_macro"').iloc[0]
    text=f'''# {phase} · HiMEX-DG\n\n{DETAIL[phase]}\n\n{chr(10).join(rows)}\n\nQuy trình chọn bằng inner CV sử dụng {configurations}. So với baseline lịch sử, Δ Macro-F1 là {100*ci.delta:+.2f} điểm %, khoảng ghép cặp 95% [{100*ci.low95:+.2f}, {100*ci.high95:+.2f}]. Bootstrap theo người, phân tầng fold × nhãn, 5.000 lần. Khoảng này điều kiện trên các dự đoán OOF đã fit.\n\nCity/site chỉ dùng để kiểm toán hậu nghiệm. Bảng nguồn ghi overlap và AUC cặp trong nguồn. CV dùng các fold lịch sử đã xem, với phạm vi thăm dò. [Kết quả P0 và đối chứng nguồn](../P0/REPORT_VI.md)\n\n[Excel]({phase}.xlsx) · [Cấu hình](CONFIG.json) · [Lựa chọn từng fold](Selections.csv) · [CI](Paired_CI.csv) · [Lỗi bổ sung](Complementarity.csv) · [Nguồn](Source_audit.csv) · [Biểu đồ](macro_f1.png)\n'''
    if (out/'FEATURE_PROTOCOL.md').is_file():
        text += '\n[Chi tiết biểu diễn](FEATURE_PROTOCOL.md)\n'
    (out/'REPORT_VI.md').write_text(text,encoding='utf8')
    if phase=='P4':
        overview=['| Phase | Quy trình | Macro-F1 | Accuracy | ROC-AUC |', '| --- | --- | ---: | ---: | ---: |']
        import pandas as pd
        for key in ('P0','P1','P2','P3','P4'):
            frame=pd.read_csv(OUT/key/('Metrics.csv' if key=='P0' else 'OOF.csv'))
            row=frame.iloc[0] if key=='P0' else frame.loc[frame.model.eq('inner_selected')].iloc[0]
            overview.append(f'| {key} | {row.model} | {row.f1_macro:.2%} | {row.accuracy:.2%} | {row.auc:.2%} |')
        contributions=sheets['Full_minus_ablation'].query('metric == "f1_macro"')
        component_text='\n'.join(f'- {r.component} chênh {100*r.delta:+.2f} điểm %, CI 95% [{100*r.low95:+.2f}, {100*r.high95:+.2f}].'
                                 for r in contributions.itertuples())
        point=result.loc[result.model.eq('inner_selected'),'f1_macro'].iat[0]
        state='đạt' if point>.9 else 'chưa đạt'
        control=pd.read_csv(out/'Conditional_summary.csv').query('metric == "f1_macro"')
        control_text='\n'.join(f'- {r.source} có {r.exchangeable_n} người trong ô hoán vị được. '
                                 f'Macro-F1 quan sát {r.observed:.2%}, null trung vị {r.q50:.2%}, p đuôi trên {r.upper_p:.3f}.'
                                 for r in control.itertuples())
        interpretation = ('Khoảng CI so với baseline chứa 0.' if ci.low95<=0<=ci.high95 else
                          'Khoảng CI so với baseline nằm phía trên 0.' if ci.low95>0 else
                          'Khoảng CI so với baseline nằm phía dưới 0.')
        closing=f'''\n## Tổng hợp P0–P4\n\n{chr(10).join(overview)}\n\nQuy trình HiMEX-DG chọn qua inner CV {state} mục tiêu >90% trên OOF. {interpretation} Sáu fold dùng cấu hình {configurations}. Tên cấu hình cao nhất trên outer OOF chỉ là thông tin mô tả.\n\nChênh lệch cấu hình đủ bốn thành phần so với từng cấu hình bỏ một thành phần, mỗi cấu hình được chỉnh bằng inner CV.\n\n{component_text}\n\nCross-task residual mô tả độ lệch so với tham chiếu Group 0 dưới các điều kiện vốn có của protocol. Chênh lệch nhiệm vụ đồng thời có thể phản ánh nội dung, yêu cầu tốc độ, quy mô và tuyển mẫu. Dùng cùng thiết bị và protocol ở nhiều nguồn có cả hai nhóm để kiểm tra khả năng tổng quát hóa trên cohort độc lập.\n\n[P0](../P0/REPORT_VI.md) · [P1](../P1/REPORT_VI.md) · [P2](../P2/REPORT_VI.md) · [P3](../P3/REPORT_VI.md) · [Đóng góp từng thành phần](Full_minus_ablation.csv)\n'''
        diagnostic=f'''\n## Đối chứng nguồn trên cấu hình cố định\n\n{control_text}\n\nKết quả áp dụng cho cấu hình chẩn đoán cố định, khác câu hỏi đánh giá quy trình chọn bằng inner CV. Giữ nguyên số người mỗi nhóm trong từng ô nguồn × fold. [Phân bố null](Conditional_null.csv) · [Tóm tắt](Conditional_summary.csv)\n'''
        (out/'REPORT_VI.md').write_text(text+closing+diagnostic,encoding='utf8')
