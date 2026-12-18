"""Check training exports against the locked cohort and summarize completed phases."""
import argparse
import json
import re

from study import LOCAL, OUT, cohort, np, pd, scores, write

PHASES=('Grid_Clock','Grid_Clock_Refit','D1','D2','D3_Representation','D3_Convolution','D4','D5')
PRIMARY={'D2':'Temporal tuned','D3_Representation':'Representation selected','D3_Convolution':'MultiRocket',
         'D4':'SSL inner-selected','D5':'Scaling inner-selected'}


def verify(phase):
    from openpyxl import load_workbook
    data,_=cohort()
    public=OUT/phase
    state=json.loads((public/'RUN_STATUS.json').read_text())
    assert state==dict(status='COMPLETED',n=258,folds=6)
    oof=pd.read_csv(LOCAL/phase/'oof.csv')
    metrics=pd.read_csv(public/'OOF.csv').set_index('model')
    assert set(metrics.index)==set(oof.model)
    for name,block in oof.groupby('model'):
        assert len(block)==258 and block.participant_id.is_unique
        a=block.set_index('participant_id').loc[data['ids']]
        np.testing.assert_array_equal(a.label,data['y'])
        np.testing.assert_array_equal(a.fold,data['fold'])
        assert a.probability.between(0,1).all()
        measured=scores(data['y'],a.probability.to_numpy())
        for metric in ('f1_macro','auc','accuracy'):
            assert np.isclose(measured[metric],metrics.loc[name,metric],rtol=0,atol=1e-12)
    wb=load_workbook(public/f'{phase}.xlsx',read_only=True,data_only=True)
    for sheet in wb:
        assert 'participant_id' not in [cell.value for cell in sheet[1]]
        assert not any(cell.data_type=='e' for row in sheet for cell in row)
    for row in wb['OOF'].values:
        if row[0]=='model':
            continue
        assert np.isclose(metrics.loc[row[0],'f1_macro'],row[2],rtol=0,atol=1e-12)
    wb.close()
    for link in re.findall(r'\]\(([^)]+)\)',(public/'REPORT_VI.md').read_text(encoding='utf8')):
        if '://' not in link:
            assert (public/link).is_file(),link
    if phase=='D1':
        replay=pd.read_csv(public/'Replay.csv')
        assert len(replay)==18 and replay.max_abs_probability_error.max()<3e-5
        assert replay.groupby('model').fold.nunique().eq(6).all()
    if phase=='D2':
        trial=pd.read_csv(public/'Trials.csv')
        assert trial.groupby('fold').size().eq(8).all() and len(trial)==48
    if phase=='D3_Convolution':
        trials=pd.read_csv(public/'Inner_trials.csv')
        selected=trials.loc[trials.selected]
        assert len(selected)==12 and selected.groupby('model').fold.nunique().eq(6).all()
    if phase=='D4':
        selections=pd.read_csv(public/'Selections.csv')
        assert len(selections)==30 and selections.loc[selections.selected].fold.nunique()==6
    if phase=='D5':
        curves=pd.read_csv(public/'Learning_curves.csv')
        full=curves.query("model == 'All windows matched'")
        assert full.sampled_points.eq(full.available_points).all()
        assert full.sampled_windows.eq(full.available_windows).all()
        assert full.query('inner == -1').fold.nunique()==6
        assert full.query('inner == -1').groupby('fold').size().eq(8).all()
        assert full.skipped_amp_steps.eq(0).all()
        assert pd.read_csv(public/'Screen.csv').groupby('fold').size().eq(14).all()
        assert len(pd.read_csv(public/'Layer_probes.csv'))==105
        historical_shapes=pd.read_csv(OUT/'D1/Historical_shapes.csv')
        assert historical_shapes.query("layer == 'Participant'").active.eq(32).all()
    return metrics


def summarize(tables):
    reference=tables['D1'].loc[['T0','T2','Duration-aware']]
    claims=['| Phần | Phương pháp | Macro-F1 | ROC-AUC | Δ Macro-F1 so với T2 và CI95% |',
            '| --- | --- | ---: | ---: | ---: |']
    for name,row in reference.iterrows():
        claims.append(f'| D1 | {name} | {row.f1_macro:.2%} | {row.auc:.2%} | — |')
    extra=[('D3_Convolution','HYDRA'),('D5','All windows matched'),('D5','All windows matched (8 epochs)')]
    for phase,name in [(p,m) for p,m in PRIMARY.items()]+extra:
        row=tables[phase].loc[name]
        t=pd.read_csv(OUT/phase/'vs_Temporal.csv')
        x=t.query("model == @name and reference_model == 'T2' and metric == 'f1_macro'").iloc[0]
        claims.append(f'| {phase} | {name} | {row.f1_macro:.2%} | {row.auc:.2%} | {100*x.delta:+.2f} [{100*x.low95:+.2f}, {100*x.high95:+.2f}] |')
    trials=pd.read_csv(OUT/'D2/Trials.csv')
    pruned=int(trials.state.eq('PRUNED').sum())
    d1=pd.read_csv(OUT/'D1/Learning_curves.csv')
    diagnost=d1[d1.epoch.eq(d1.best_epoch)].groupby('model').validation_loss.agg(['mean','std'])
    train_text=' · '.join(f'{k} BCE {r["mean"]:.3f} (SD seed {r["std"]:.3f})' for k,r in diagnost.iterrows())
    replay=pd.read_csv(OUT/'D1/Replay.csv').max_abs_probability_error.max()
    structure=pd.read_csv(OUT/'D3_Representation/Selections.csv').model.value_counts()
    representation=' · '.join(f'{k} ({v}/6)' for k,v in structure.items())
    coverage=pd.read_csv(OUT/'D3_Representation/Coverage.csv').median_sample_fraction.iloc[0]
    ssl=pd.read_csv(OUT/'D4/Selections.csv').query('selected').model.value_counts()
    choices=' · '.join(f'{k} ({v}/6)' for k,v in ssl.items())
    s=tables['D4']
    ssl_screen=' · '.join(f'{k} {s.loc[k,"f1_macro"]:.2%}' for k in
                        ('Scratch','Masked frozen','Masked fine-tune','Contrastive frozen','Contrastive fine-tune'))
    ssl_delta=pd.read_csv(OUT/'D4/vs_Scratch.csv').query("model == 'SSL inner-selected' and metric == 'f1_macro'").iloc[0]
    auditor=pd.read_csv(OUT/'D4/Source_audit.csv')
    source=' · '.join(f'{r.scope}, n={r.n}, AUC theo cặp trong nguồn {r.within_source_auc:.2%}' for r in
                      auditor.query("model == 'SSL inner-selected'").itertuples())
    latest=pd.read_csv(OUT/'D2/Temporal_errors.csv').query("model == 'Temporal tuned' and reference_model == 'T2'").iloc[0]
    grid=pd.read_csv(OUT/'Grid_Clock/vs_Grid.csv').query("model == 'clock fit / clock input' and metric == 'f1_macro'").iloc[0]
    hybrids=tables['Grid_Clock_Refit']
    grid_text=' · '.join(f'{k} {r.f1_macro:.2%}' for k,r in hybrids.iterrows())
    x=pd.read_csv(OUT/'Grid_Clock_Refit/Feature_columns.csv').sort_values('fraction_above_point001',ascending=False).head(3)
    precision=' · '.join(f'{r.block}/{r.feature} ({r.fraction_above_point001:.2%})' for r in x.itertuples())
    scale=pd.read_csv(OUT/'D5/Matched_comparisons.csv').query('metric == "f1_macro"')
    scale_text=' · '.join(f'{r.model} so với {r.reference_model} {100*r.delta:+.2f} điểm % '
                         f'[{100*r.low95:+.2f}, {100*r.high95:+.2f}]' for r in scale.itertuples())
    full_auc=pd.read_csv(OUT/'D5/Matched_comparisons.csv').query(
        "model == 'All windows matched (8 epochs)' and reference_model == 'Panel6 matched (8 epochs)' and metric == 'auc'").iloc[0]
    measured=pd.read_csv(OUT/'D5/GPU_pilot.csv').set_index('model')
    full_speed=measured.loc['All windows']
    panel_speed=measured.loc['Pooled32']
    ablation=pd.read_csv(OUT/'D5/Screen.csv').groupby('model').bce.mean().sort_values()
    d5_selected=pd.read_csv(OUT/'D5/Selections.csv').model.value_counts()
    d5_text=' · '.join(f'{k} ({v}/6)' for k,v in d5_selected.items())
    bottleneck_names=['Pooled32','CNN stride 2','Window tokens 16','Stroke tokens 4','Context 12 strokes',
                      'Hidden 64 heads 2','Hidden 128 heads 2','Flat14x32','Cross-task + Flat14x32']
    inner_text=' · '.join(f'{name} {ablation[name]:.3f}' for name in bottleneck_names)
    decoder=pd.read_csv(OUT/'D5/Layer_probes.csv').query("stage == 'Participant readout' and target == 'speed_rms'")
    decoder_text=' · '.join(f'{r.model} R² {r.r2:.3f} ({r.dim} chiều)' for r in decoder.itertuples())
    conv=pd.read_csv(OUT/'D3_Representation/Long_window_runtime.csv').query('epoch <= 2')
    native=float(conv.loc[conv.backend.eq('Native Conv1d'),'seconds'].median())
    gemm=float(conv.loc[conv.backend.eq('Unfold/GEMM'),'seconds'].median())
    convolution=tables['D3_Convolution']
    convolution_text=' · '.join(
        f'{k} {convolution.loc[k+" A3 progress","f1_macro"]:.2%} → {convolution.loc[k,"f1_macro"]:.2%}'
        for k in ('MultiRocket','HYDRA'))
    overall=pd.concat([tables['D1'],*(tables[p].drop(reference.index) for p in PRIMARY)],axis=0)
    best_name=overall.f1_macro.idxmax()
    best_score=overall.f1_macro.max()
    text=f"""# DiaGraMo · Kết quả Temporal Engineering Optimization

Hoàn tất các đối chứng và quy trình nested CV trên 258 người với sáu outer folds và ba inner folds. Ngưỡng quyết định là 0,5. Cấu hình được lựa chọn trong từng outer Train. Cùng cohort đã được dùng trong các nghiên cứu trước.

Điểm Macro-F1 Temporal cao nhất khi mô tả OOF là **{best_score:.2%}** của **{best_name}**. Baseline Kinematic lịch sử đạt **84,72%**.

{chr(10).join(claims)}

## Hội tụ và ngân sách

Phát lại đủ 18 checkpoint lịch sử. Sai lệch xác suất tuyệt đối lớn nhất là {replay:.2g}. So sánh ba seed trên cùng development split ở epoch có BCE validation thấp nhất cho mỗi seed. {train_text}. D1 ghi gradient trước clip và độ bão hòa clip. D2 hoàn tất 48 trial Optuna, trong đó {pruned} bị prune. So với T2, Temporal tuned sửa {latest.corrected} quyết định sai và làm sai thêm {latest.regressed}, với {latest.both_wrong} lỗi chung.

## Cửa sổ, pooling và SSL

Screen D3 thay độc lập độ dài cửa sổ, token count, stride, pooling, nhóm kênh và augmentation. Cấu hình chọn theo inner folds là {representation}. Các mẫu T2 dùng trong cửa sổ 128 mặc định chiếm trung vị {coverage:.1%} số mẫu mỗi task. Tỷ lệ này giới hạn khả năng suy rộng sang model dùng mọi cửa sổ. Các ridge probe dùng cùng split development để kiểm tra lượng thông tin giải mã được sau từng tầng.

Ở đối chứng convolution, chuyển từ nén toàn recording sang cửa sổ 320 ms cho Macro-F1 {convolution_text}. Mỗi task đóng góp tối đa bốn cửa sổ trong phép thử này.

D4 chọn {choices} trong sáu outer Train. Các đối chứng khóa trước trên toàn OOF gồm {ssl_screen}. Chênh lệch của SSL inner-selected so với scratch là {100*ssl_delta.delta:+.2f} điểm phần trăm với CI95% [{100*ssl_delta.low95:+.2f}, {100*ssl_delta.high95:+.2f}]. Ngân sách pretrain bốn epoch giới hạn kết luận đối với dữ liệu không nhãn lớn hơn và thời lượng pretrain dài hơn. Audit nguồn cho quy trình SSL inner-selected ghi {source}. Chỉ các nguồn có đủ hai lớp mới góp vào kiểm toán này.

## Information Bottleneck và GPU Scaling

Tensor lịch sử của T0, T2 và Duration-aware đều kết thúc ở 32 chiều mỗi người. D5 đối chiếu readout giữ đủ 14 task ở 448 chiều, thêm cross-task attention, tăng độ rộng lên 64/128 và thay số token/context ở cùng số tham số. BCE trung bình trên inner folds ở mốc 4 epoch gồm {inner_text}. Cấu hình có BCE thấp nhất ở mốc này là {ablation.index[0]} ({ablation.iloc[0]:.3f}). Lựa chọn sau vòng finalist là {d5_text}.

Chênh lệch ghép cặp D5 cùng thiết kế huấn luyện và CI95% {scale_text}. Các fit full xử lý toàn bộ cửa sổ T2 kể cả phần cuối đoạn. Bộ đọc probe tốc độ vật lý từ vector cuối cho {decoder_text}. Probe đo tính giải mã được, còn Macro-F1 đo tổng quát hóa nhãn. Điểm probe tăng hoặc giảm có thể khác hướng Macro-F1 trên cùng contrast.

Ở 8 epoch, full tăng ROC-AUC {100*full_auc.delta:+.2f} điểm phần trăm so với panel sáu cửa sổ, với CI95% [{100*full_auc.low95:+.2f}, {100*full_auc.high95:+.2f}]. Macro-F1 ở ngưỡng cố định 0,5 gần như giữ nguyên. Hai thước đo cho thấy ảnh hưởng khác nhau lên thứ hạng xác suất và quyết định cuối. Đây là một so sánh thăm dò trong nhiều contrast.

Pilot ghi {panel_speed.participants_per_second:.1f} người/s và {panel_speed.allocated_mib:.0f} MiB tensor đỉnh cho Panel6, {full_speed.participants_per_second:.1f} người/s và {full_speed.allocated_mib:.0f} MiB cho full. Backend SDPA của full là `{full_speed.backend}`. Với cửa sổ 256, thay cách thực thi convolution từ native sang unfold/GEMM giảm thời gian trung vị hai epoch đầu từ {native:.2f} xuống {gemm:.2f} giây và qua kiểm tra forward/gradient. Đối chiếu toàn cửa sổ có hai mốc cố định 4 và 8 epoch. Thiết lập hiện tại dùng GPU cục bộ. [Tensor lịch sử](D1/Historical_shapes.csv) · [Pilot](D5_Pilot/REPORT_VI.md)

## Grid và Clock

Tái fit Clock và Grid cho Δ Macro-F1 {100*grid.delta:+.2f} điểm phần trăm với CI95% [{100*grid.low95:+.2f}, {100*grid.high95:+.2f}]. Đổi đầu vào trên cùng cây giữ nguyên quyết định. Các descriptor nhạy nhất theo tỷ lệ thay đổi tương đối chuẩn hóa trên 0,001 là {precision}. Kết quả fit với phép thay block và làm tròn mô tả mức nhạy của model đã huấn luyện {grid_text}. Bằng chứng này áp dụng cho LightGBM A2 và thiếu kiểm chứng trên cohort mới.

## Kết luận

Các đối chứng cho thấy giới hạn runtime có thể giảm bằng cách thực thi convolution và dùng AMP với SDPA. Ở ngân sách D5, giữ thêm token hoặc tăng chiều ẩn đã cải thiện quy trình lựa chọn so với Pooled32, nhưng mốc toàn cửa sổ và các readout rộng chưa cho thấy lợi thế Macro-F1 so với Duration-aware lịch sử. Khoảng cách train–validation và độ nhạy giữa seed, cùng hạn chế hỗ trợ nhãn theo nguồn, vẫn giới hạn khả năng quy mức điểm hiện tại về một nguyên nhân duy nhất. Phạm vi thực nghiệm là GPU cục bộ và cohort Czech hiện có.

[D1](D1/REPORT_VI.md) · [D2](D2/REPORT_VI.md) · [D3 Temporal](D3_Representation/REPORT_VI.md) · [D3 MultiRocket/HYDRA](D3_Convolution/REPORT_VI.md) · [D4 SSL](D4/REPORT_VI.md) · [D5 Bottleneck và GPU Scaling](D5/REPORT_VI.md) · [Grid–Clock](Grid_Clock/REPORT_VI.md) · [Grid–Clock refit](Grid_Clock_Refit/REPORT_VI.md) · [Protocol](PROTOCOL_VI.md)
"""
    (OUT/'REPORT_VI.md').write_text(text,encoding='utf8')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--ready',action='store_true')
    opts=parser.parse_args()
    tables={}
    for name in PHASES:
        if (OUT/name/'RUN_STATUS.json').is_file():
            tables[name]=verify(name)
            print(name,'validated',flush=True)
        else:
            print(name,'pending',flush=True)
    if len(tables)==len(PHASES):
        summarize(tables)
        write(OUT/'RUN_STATUS.json',dict(status='COMPLETED',n=258,outer=6,inner=3,phases={p:'COMPLETED' for p in PHASES}))
    elif not opts.ready:
        raise SystemExit('Required phase output is pending')
