"""Summarize the four completed phases using their immutable aggregate outputs."""
import json
from shared import OUT, pd


def summarize():
    stages={}
    for phase in ('A1','A2','A3','A4'):
        path=OUT/phase
        state=json.loads((path/'RUN_STATUS.json').read_text())
        assert (state['status'],state['n'],state['folds'])==('COMPLETED',258,6)
        stages[phase]=(pd.read_csv(path/'OOF.csv').set_index('model'),
                       pd.read_csv(path/'Paired_CI.csv').query('metric == "f1_macro"').set_index('model'))
    historical=stages['A1'][0].loc['Historical']
    table=['| Phần | Phương pháp | Macro-F1 OOF | ROC-AUC | Δ F1 và CI95% (điểm %) |',
           '| --- | --- | ---: | ---: | ---: |',
           f'| Baseline | Kinematic LightGBM lịch sử | {historical.f1_macro:.2%} | {historical.auc:.2%} | 0,00 |']
    for phase,(table_scores,ci) in stages.items():
        largest=table_scores.drop('Historical').f1_macro.idxmax()
        for name in sorted({largest,*(['Inner-selected'] if 'Inner-selected' in table_scores.index else [])}):
            x=ci.loc[name]
            row=table_scores.loc[name]
            table.append(f'| {phase} | {name} | {row.f1_macro:.2%} | {row.auc:.2%} | {100*x.delta:+.2f} [{100*x.low95:+.2f}, {100*x.high95:+.2f}] |')
    fidelity=pd.read_csv(OUT/'A2/Signal_fidelity.csv').query('metric in ["arc_length", "acceleration_rms", "jerk_rms"]')
    fidelity_table=fidelity.pivot(index='mode',columns='metric',values='median')
    fidelity_text='\n'.join(f'- {mode}: đường đi {val.arc_length:.3f}, gia tốc {val.acceleration_rms:.3f}, jerk {val.jerk_rms:.3f}.'
                            for mode,val in fidelity_table.iterrows())
    source=pd.read_csv(OUT/'A4/Conditional_summary.csv').query('metric == "f1_macro"')
    source_names={'id_city':'Cấp thành phố','id_school_ppp':'Cấp địa điểm thu thập'}
    source_text=' '.join(f'{source_names[row.source]} có {row.exchangeable_n} người trong ô đổi được nhãn và p đuôi trên của ΔF1 là {row.p:.3f}.'
                         for row in source.itertuples())
    trials=pd.read_csv(OUT/'A1/Trials.csv')
    probes=trials.query('policy == "fixed_probe"').copy()
    probes['trees']=probes.parameters.map(lambda value: next(iter(json.loads(value).values())))
    peak=probes.groupby(['family','trees']).f1.mean().reset_index()
    peak=peak.loc[peak.groupby('family').f1.idxmax()]
    probe_text=' · '.join(f'{r.family} {r.trees} cây ({r.f1:.2%})' for r in peak.itertuples())
    winners=pd.read_csv(OUT/'A1/Selections.csv').query('selected == True')
    winner_text=', '.join(f'{key} ({count}/6)' for key,count in winners.family.value_counts().items())
    drops=pd.read_csv(OUT/'A4/Group_drop_paired.csv').query('metric == "f1_macro"').sort_values('delta',ascending=False)
    largest=drops.iloc[0]
    shap=pd.read_csv(OUT/'A4/SHAP_groups.csv').sort_values('mean_abs_sum',ascending=False).iloc[0]
    rocket=stages['A3'][0]
    ka=stages['A1'][0].loc['Inner-selected','f1_macro']
    kb=stages['A2'][0].loc['Inner-selected','f1_macro']
    (OUT/'REPORT_VI.md').write_text(f'''# DiaGraMo · Kết quả Advanced Signal Processing

Baseline Kinematic LightGBM lịch sử đạt Macro-F1 84,72%. Quy trình chọn bằng inner CV ở A1 đạt {ka:.2%}, ở A2 đạt {kb:.2%}. Các dòng cao nhất theo từng phần trong bảng là mô tả trên outer OOF, với cùng 258 người và sáu fold đã được nghiên cứu trước. CI ghép cặp theo fold × nhãn mô tả biến thiên có điều kiện trên bộ dự đoán đã fit.

{chr(10).join(table)}

## Số cây và lựa chọn inner CV

Trong các thử nghiệm cố định số cây và giữ nguyên các tham số khác, điểm Macro-F1 inner trung bình cao nhất theo họ là {probe_text}. Quy trình A1 chọn {winner_text} ở sáu fold. Cấu hình tham chiếu cùng tham gia mỗi lượt chọn.

## Fidelity và đóng góp block

Tỷ số trung vị sau xử lý so với native, trên 24 người chọn ngẫu nhiên. Tỷ số gần 1 cho một chỉ số chưa đảm bảo giữ được cấu trúc của chỉ số khác.

{fidelity_text}

Các ablation ghép cặp A4 so sánh cấu hình K + tất cả block grid khi bỏ từng block. TreeSHAP tính trên người Test trong đúng fold, với kiểm tra cộng tính logit. AUC trong nguồn và eta² trong từng nhãn mô tả liên hệ với nguồn thu thập. Đối chứng nguồn của ΔF1 dùng cấu hình cố định. {source_text} Thiếu chồng lấp nhãn giữa các địa điểm giới hạn khả năng diễn giải đóng góp của nguồn.

Trong đối chiếu drop-one, chênh lệch Macro-F1 lớn nhất khi giữ một block là {largest.removed}, {100*largest.delta:+.2f} điểm % (CI95% [{100*largest.low95:+.2f}, {100*largest.high95:+.2f}]). Nhóm {shap.group} đứng đầu theo tổng trị tuyệt đối SHAP, một thước đo phụ thuộc số cột và tương quan. A3 ghi nhận Macro-F1 độc lập {rocket.loc['MultiRocket','f1_macro']:.2%} cho MultiRocket và {rocket.loc['HYDRA','f1_macro']:.2%} cho HYDRA. Phép so sánh này dùng tensor 128 vị trí và cấu hình kernel đã khóa. Nó chưa cho biết mức điểm khi giữ nguyên thời gian vật lý hoặc dùng ngân sách convolution lớn hơn.

## Quyết định

Giữ Kinematic LightGBM làm baseline chính. Mở rộng không gian tuning và cho phép early stopping chưa tạo được lợi thế trên outer OOF. Các kết quả inner khác nhau theo họ ở vùng 90–150 cây, nên điểm đỉnh ở khoảng 95 cây trong E0 chỉ mô tả cấu hình đã khảo sát ở đó. Mức 90% Macro-F1 chưa đạt. Tín hiệu thăm dò của bộ đặc trưng dùng timestamp lượng tử hóa cần được kiểm tra lại trên cohort độc lập. Chênh lệch khi giữ Wavelet Packet và sự suy giảm jerk sau smoothing là hai kết quả có thể dùng để thiết kế phép thử tiếp theo với fidelity được đo trước khi fit.

[Tuning A1](A1/REPORT_VI.md) · [Tín hiệu A2](A2/REPORT_VI.md) · [MultiRocket và HYDRA](A3/REPORT_VI.md) · [Source-aware XAI](A4/REPORT_VI.md) · [Quy trình](PROTOCOL_VI.md)
''',encoding='utf8')


if __name__=='__main__':
    summarize()
