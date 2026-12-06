"""Generate the aggregate Vietnamese Phase 3 report and plot bundle."""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from p3_common import AUDIT, LOCAL, OUT, csv
from temporal_preprocessing_source_audit.evaluation import paired
from temporal_preprocessing_source_audit.report import percent, table


BLUE, ORANGE, GREEN = '#22658e', '#b34a22', '#24816b'


def read(name):
    path=OUT/f'{name}.csv'
    return pd.read_csv(path) if path.is_file() else pd.DataFrame()


def save(fig,name):
    folder=OUT/'figures'
    folder.mkdir(parents=True,exist_ok=True)
    for extension in ['png','svg']:
        path = folder/f'{name}.{extension}'
        fig.savefig(path,dpi=180,facecolor='white')
        if extension == 'svg':
            source = path.read_text(encoding='utf8')
            cleaned = '\n'.join(line.rstrip() for line in source.splitlines())
            path.write_text(cleaned+'\n',encoding='utf8',newline='\n')
    plt.close(fig)


def plots(null, observed, curves, dev, robustness):
    if len(null) and len(observed):
        fig,axes=plt.subplots(2,2,figsize=(10,6),layout='constrained')
        for i,key in enumerate(['id_city','id_school_ppp']):
            part=null[null.condition.eq(key)&null.scope.eq('all')]
            for j,metric in enumerate(['f1_macro','auc']):
                ax=axes[i,j]
                points = 100*part[metric]
                ax.hist(points,bins=14,color=BLUE,alpha=.8,label='Hoán vị trong nguồn × fold')
                for mode,color,style,label in [('kinematic',ORANGE,'-','Kinematic quan sát'),
                                               ('source_only',GREEN,'--','Đối chứng chỉ dùng nguồn')]:
                    idx=observed.condition.eq(key)&observed.scope.eq('all')&observed.model.eq(mode)
                    value = 100*observed.loc[idx,metric].iat[0]
                    ax.axvline(value,color=color,linestyle=style,label=label)
                    points = pd.concat([points,pd.Series([value])])
                name = 'City' if i == 0 else 'Site'
                ax.set(title=f'{name} · {"Macro-F1" if j==0 else "ROC-AUC"}',xlabel='Điểm (%)',ylabel='Số lần',
                       xlim=(max(0,5*np.floor((points.min()-1)/5)), min(101,5*np.ceil((points.max()+1)/5))))
        handles,labels=axes[0,0].get_legend_handles_labels()
        fig.legend(handles,labels,ncol=3,loc='outside lower center')
        save(fig,'source_conditioned_null')
    if len(curves):
        fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
        for fold,part in curves[curves.scope.eq('outer_fixed_train')].groupby('fold'):
            axes[0].plot(part.epoch,part.online_train_bce,alpha=.7,label=f'T0 fold {fold}')
        for seed,part in curves[curves.scope.eq('historical_development')].groupby('seed'):
            axes[1].plot(part.epoch,part.validation_bce,label=f'T0 seed {int(seed)}')
        for ax,title in zip(axes,['Loss online Train · sáu fold T0','Loss validation · development T0 lịch sử']):
            ax.set(title=title,xlabel='Epoch',ylabel='BCE')
            ax.grid(alpha=.2)
            ax.legend(ncols=2,fontsize=8)
        save(fig,'historical_learning_curves')
    calibration=read('CALIBRATION')
    if len(calibration):
        fig,ax=plt.subplots(figsize=(6,5),layout='constrained')
        ax.plot([0,1],[0,1],color='#777777',linestyle='--',label='Khớp tỷ lệ quan sát')
        for name,part in calibration.groupby('model'):
            ax.plot(part.predicted,part.observed,marker='o',label=name)
        ax.set(xlim=(0,1),ylim=(0,1),xlabel='Xác suất OOF trung bình',ylabel='Tỷ lệ group 1',title='Calibration OOF · 10 khoảng đều')
        ax.legend()
        save(fig,'temporal_calibration')
    if len(dev):
        fig,axes=plt.subplots(1,3,figsize=(13,4),layout='constrained')
        for (name,part),color in zip(dev.groupby('model'),[BLUE,ORANGE]):
            axes[0].plot(part.epoch,part.online_train_bce,linestyle='--',label=name,color=color)
            axes[1].plot(part.epoch,part.val_bce,label=name,color=color)
            best = part.loc[part.val_bce.idxmin()]
            axes[1].scatter(best.epoch,best.val_bce,color=color,zorder=3)
            axes[2].plot(part.epoch,part.grad_preclip_mean,label=name,color=color)
        axes[2].axhline(1,color='#777777',linestyle=':',label='Ngưỡng clip')
        for ax,title,y_label in zip(axes,['Train online','Inner validation','Gradient trước clip'],['BCE','BCE','Gradient norm trung bình']):
            ax.set(title=title,xlabel='Epoch',ylabel=y_label,xlim=(1,28))
            ax.grid(alpha=.2)
            ax.legend(fontsize=8)
        save(fig,'matched_development')
    if len(robustness):
        fig,axes=plt.subplots(1,2,figsize=(10,4.5),layout='constrained')
        whole=robustness[robustness.source_field.eq('all')]
        scenarios=['translation','scale','clock','pressure']
        for i,(name,part) in enumerate(whole.groupby('model')):
            part=part.set_index('scenario').reindex(scenarios)
            for ax,metric in zip(axes,['prediction_agreement','delta_f1_macro']):
                ax.scatter(100*part[metric],np.arange(len(scenarios))+(.19*(i-1)),label=f'{name} (n={int(part.n.max())})')
        for ax,title in zip(axes,['Tỷ lệ giữ nguyên nhãn (%)','Δ Macro-F1 (điểm %)']):
            ax.set(yticks=range(4),yticklabels=scenarios,xlabel=title,ylim=(3.45,-.45))
            ax.grid(axis='x',alpha=.25)
        axes[1].axvline(0,color='#777777',linestyle='--',lw=1)
        handles,labels=axes[0].get_legend_handles_labels()
        fig.legend(handles,labels,ncol=3,loc='outside lower center')
        save(fig,'acquisition_robustness')


def linked(names):
    return ' · '.join(f'[{name}]({name})' for name in names if (OUT/name).is_file())


def motor_intervals():
    predictions = LOCAL/'DEVELOPMENT_OUTER_PREDICTIONS.csv'
    if not predictions.is_file():
        return pd.DataFrame()
    held_out = pd.read_csv(predictions)
    locked = pd.read_csv(AUDIT/'audit_cohort.csv', usecols=['participant_id', 'label', 'fold'])
    match = held_out.merge(locked, on=['participant_id', 'label'], validate='one_to_one')
    assert len(match) == len(held_out) == 43 and match.fold.nunique() == 1
    keys = ['participant_id', 'label', 'fold']
    motor = match[keys+['motor_raw']].rename(columns={'motor_raw': 'probability'})
    baseline = match[keys+['T2_reference']].rename(columns={'T2_reference': 'probability'})
    rows = paired(motor, baseline, 'motor_raw', 'one_locked_outer_fold_exploratory', 'all', 'T2_reference')
    csv(OUT/'MOTOR_OUTER_PAIRED.csv', rows)
    return pd.DataFrame(rows)


def main():
    null,obs,nul_summary,support = map(read,['PERMUTATION_NULL','PERMUTATION_OBSERVED','PERMUTATION_SUMMARY','PERMUTATION_SUPPORT'])
    exact=read('PERMUTATION_SITE_EXACT')
    temp,folds,curves,interest = map(read,['TEMPORAL_OOF_METRICS','TEMPORAL_FOLD_VARIABILITY','HISTORICAL_LEARNING_CURVES','OOF_DECISION_CHANGES'])
    dev,select,motor,heldout=map(read,['DEVELOPMENT_CURVES','DEVELOPMENT_SELECTION','MOTOR_INPUT_FIDELITY','MOTOR_OUTER_DIAGNOSTIC'])
    robustness,motion=map(read,['ACQUISITION_ROBUSTNESS','ACQUISITION_MOTION_FIDELITY'])
    intervals = motor_intervals()
    plots(null,obs,curves,dev,robustness)
    status=json.loads((OUT/'RUN_STATUS.json').read_text(encoding='utf8'))
    states=table(['Phase','Trạng thái'],[(key,value['status']) for key,value in status.items() if key in 'ABCDE'])
    a = 'Kết quả đang chờ đủ lần hoán vị.'
    if len(nul_summary):
        a = table(['Điều kiện','Phạm vi','Chỉ số','n','Quan sát (%)','Null p2,5 / p50 / p97,5 (%)','p đuôi trên'],
           [(r.condition,r.scope,r.metric,r.n,percent(r.observed),' / '.join(percent(v) for v in (r.q025,r.q500,r.q975)),
             f'{r.upper_p:.2f}') for r in nul_summary.itertuples()])
        controls=obs[obs.model.eq('source_only')&obs.scope.eq('all')].set_index('condition')
        a += ('\n\nĐối chứng chỉ dùng xác suất theo nguồn từ Train đạt Macro-F1 '
              f'{percent(controls.loc["id_city","f1_macro"])}% theo city và '
              f'{percent(controls.loc["id_school_ppp","f1_macro"])}% theo site. '
              'Đây là phép đối chiếu riêng với đầu vào nguồn trực tiếp trong chính cohort này.')
        if len(exact):
            row=exact.query('scope == "all" and metric == "f1_macro"').iloc[0]
            loc=exact.query('scope == "within_source_pairs" and metric == "auc"').iloc[0]
            a += (f'\n\nVới site × fold, liệt kê đủ {int(row.assignments)} cách gán nhãn khác nhau, '
                  f'tái sử dụng {int(row.reused)} bộ fit trùng từ Monte Carlo. '
                  f'p chính xác của Macro-F1 toàn cohort là {row.exact_upper_p:.4f} và của AUC cặp trong site là '
                  f'{loc.exact_upper_p:.4f}. p chính xác là tỷ lệ gán nhãn có điểm ít nhất bằng điểm quan sát.')
    supp = 'Đang kiểm tra hỗ trợ hoán vị.'
    if len(support):
        supp=table(['Nguồn','Số nguồn có hai lớp','Ô nguồn × fold hoán vị được','Người trong ô hoán vị được'],
                   [(r.condition,f'{r.mixed_sources}/{r.sources}',r.mixed_cells,r.exchangeable_participants) for r in support.itertuples()])
    b='Đang kiểm toán checkpoint và OOF.'
    if len(temp):
        f=folds.set_index(['model','role'])
        b=table(['Mô hình','OOF F1 (%)','OOF AUC (%)','OOF Brier','ECE-10','BCE Train / OOF','SD F1 outer fold (điểm %)'],
                [(r.model,percent(r.f1_macro),percent(r.auc),f'{r.brier:.3f}',f'{r.ece_10:.3f}',
                 f'{f.loc[(r.model,"train"),"bce_mean"]:.3f} / {r.bce:.3f}',
                 percent(f.loc[(r.model,'outer_test'),'f1_macro_std'])) for r in temp.itertuples()])
        delta=interest[interest.scope.eq('all')]
        pairs=', '.join(f'{r.model} với {r.reference} đổi {r.flips}, sửa đúng {r.corrected}, sai thêm {r.regressed}'
                        for r in delta.itertuples())
        b+='\n\nỞ ngưỡng 0,5, '+pairs+'. Độ lệch giữa Train và OOF cho thấy vấn đề tổng quát hóa hoặc calibration đáng nghiên cứu.'
    c='Đang tính kênh motor-aware hoặc chạy đối chứng development.'
    if len(motor):
        c=(f'Kiểm tra toàn cohort xác nhận 17/21 kênh và cấu trúc segment khớp chính xác với T2. '
           f'Bộ lọc nhận {int(motor.spikes.sum()):,} khoảng vận tốc có đỉnh cô lập trên '
           f'{int(motor.valid_velocity.sum()):,} khoảng hợp lệ. Tỷ số RMS gia tốc gộp của kênh motor so với T2 là '
           f'{percent(np.sqrt(motor.motor_acc_energy.sum()/motor.original_acc_energy.sum()))}%.')
    development='Đang chờ kết quả đầy đủ development.'
    if len(select):
        development=table(['Model','Quy tắc','Epoch','Train BCE online','Val BCE','Val F1 (%)','Val AUC (%)','Gradient trước clip','Update bị clip (%)'],
            [(r.model,r.selection,r.epoch,f'{r.online_train_bce:.3f}',f'{r.val_bce:.3f}',percent(r.val_f1_macro),
              percent(r.val_auc),f'{r.grad_preclip_mean:.3f}',percent(r.clipped_fraction)) for r in select.itertuples()])
    hold='Đang chờ đối chiếu model trên outer fold đã giữ ngoài development.'
    if len(heldout):
        hold=table(['Model','n Test','Macro-F1 (%)','ROC-AUC (%)','Brier'],[(r.model,r.n,percent(r.f1_macro),
                   percent(r.auc),f'{r.brier:.3f}') for r in heldout.itertuples()])
    d='Đang chờ kết quả perturbation.'
    if len(robustness):
        d=table(['Checkpoint','Can thiệp','n','Giữ nhãn (%)','|Δp| trung bình','Δ F1 (điểm %)','Δ AUC (điểm %)'],
          [(r.model,r.scenario,r.n,percent(r.prediction_agreement),f'{r.mean_abs_delta:.3f}',percent(r.delta_f1_macro),
            percent(r.delta_auc)) for r in robustness[robustness.source_field.eq('all')].itertuples()])
    fidelity = ''
    if len(motion):
        display_metrics = ['duration', 'contact_path', 'velocity_rms', 'acceleration_rms', 'jerk_rms', 'pressure_rms']
        ratios = motion[motion.metric.isin(display_metrics)].pivot(index=['model', 'scenario'], columns='metric', values='median_ratio')
        fidelity = '\n\n' + table(['Checkpoint', 'Can thiệp', 'Thời lượng', 'Quãng đường', 'RMS tốc độ', 'RMS gia tốc',
                                    'RMS jerk', 'RMS pressure'],
                                  [(name, scenario, *(f'{row[key]:.4f}' for key in display_metrics))
                                   for (name, scenario), row in ratios.iterrows()])
        fidelity += ('\n\nMỗi số là trung vị giữa người của tỷ số trung vị giữa recording, so với identity của cùng người. '
                     'Với clock ×1,005 và cùng khoảng đo, tỷ số kỳ vọng là 1,005 cho thời lượng, '
                     '1/1,005 cho tốc độ, 1/1,005² cho gia tốc và 1/1,005³ cho jerk. '
                     'T2 và motor-aware dựng lại lưới lấy mẫu theo thời gian và kiểm tra lại biên, '
                     'nên tỷ số sau preprocessing có thể lệch khỏi các hệ số lý tưởng.')
    phase_c='Kết quả motor-aware còn đang được đo.'
    if len(heldout) and len(select) and set(heldout.model)=={'T2_reference','motor_raw'}:
        selected=select[select.selection.eq('best_inner_BCE')].set_index('model')
        points=heldout.set_index('model')
        delta_bce=selected.loc['motor_raw','val_bce']-selected.loc['T2_reference','val_bce']
        delta_f1=points.loc['motor_raw','f1_macro']-points.loc['T2_reference','f1_macro']
        delta_auc=points.loc['motor_raw','auc']-points.loc['T2_reference','auc']
        phase_c=(f'Motor-aware chênh Val BCE {delta_bce:+.3f} và trên outer fold 43 người, chênh Macro-F1 '
                 f'{percent(delta_f1)} và AUC {percent(delta_auc)} điểm % so với T2 development. '
                 'So sánh này có một split, thuộc phạm vi thăm dò và chưa ước lượng độ ổn định qua sáu fold.')
        if len(intervals) and 'metric' in intervals:
            band = intervals.set_index('metric')
            if {'f1_macro', 'auc'} <= set(band.index):
                f1, auc = band.loc['f1_macro'], band.loc['auc']
                phase_c += (f' Khoảng bootstrap ghép cặp 95% cho ΔF1 là {percent(f1.low95)} đến '
                            f'{percent(f1.high95)} điểm %, và cho ΔAUC là {percent(auc.low95)} đến '
                            f'{percent(auc.high95)} điểm %. Lấy lại mẫu 5.000 lần trong từng lớp, seed 42. '
                            'Khoảng này chỉ phản ánh biến thiên theo mẫu Test với hai checkpoint đã cố định.')
                if all(row.low95 <= 0 <= row.high95 for row in (f1, auc)):
                    phase_c += ' Cả hai khoảng chứa 0, nên mức tăng quan sát cần được kiểm chứng trên dữ liệu độc lập.'
        if delta_bce < 0 and delta_f1 > 0 and delta_auc > 0:
            phase_c += ' Ba điểm ước lượng đều thuận lợi cho motor-aware trên split đã dùng.'
        else:
            phase_c += ' Lượt thử này chưa cho thấy cải thiện nhất quán qua tiêu chí chọn epoch và hai chỉ số phân biệt.'
    answer_a='Đang chờ đủ cả hai phân bố null để đối chiếu Kinematic.'
    if len(nul_summary):
        measures=nul_summary[nul_summary.scope.eq('all') & nul_summary.metric.eq('f1_macro')]
        claims = [f'{r.condition} p={r.upper_p:.2f} (null trung vị {percent(r.q500)}%)' for r in measures.itertuples()]
        evidence = 'Có ít nhất một đối chiếu vượt giới hạn null ở mức đuôi trên 0,05.' if measures.upper_p.le(.05).any() else 'Macro-F1 quan sát chưa vượt đối chứng điều kiện ở mức đuôi trên 0,05.'
        answer_a=('Mô hình chỉ dùng nguồn đạt điểm cao trong cohort này. ' + evidence + ' ' + ', '.join(claims) + '.')
    answer_b='Đang chờ kết quả development T2.'
    if len(select) and 'T2_reference' in select.model.values:
        ref=select[select.model.eq('T2_reference')].set_index('selection')
        best,end=ref.loc['best_inner_BCE'],ref.loc['fixed_28']
        answer_b=(f'T2 đạt Val BCE thấp nhất {best.val_bce:.3f} tại epoch {int(best.epoch)}, so với {end.val_bce:.3f} tại epoch 28. '
                  f'Train BCE online tương ứng là {best.online_train_bce:.3f} và {end.online_train_bce:.3f}. '
                  f'Ở epoch 28, {percent(end.clipped_fraction)}% update vượt ngưỡng gradient norm 1,0 trước clip. '
                  'Gradient lịch sử của T1/T2 chỉ có thể khảo sát ở head cuối fit.')
        if int(best.epoch) < int(end.epoch) and end.online_train_bce < best.online_train_bce and end.val_bce > best.val_bce:
            answer_b += (f' Train loss tiếp tục giảm trong khi validation BCE tăng {end.val_bce-best.val_bce:.3f} so với mốc đã chọn. '
                         f'Validation Brier đi từ {best.val_brier:.3f} đến {end.val_brier:.3f} và Macro-F1 từ '
                         f'{percent(best.val_f1_macro)}% đến {percent(end.val_f1_macro)}%. Loss Train vẫn thay đổi rõ khi kết thúc lịch. '
                         'Sự khác nhau giữa các chỉ số và phạm vi một split giới hạn kết luận về hội tụ và overfitting muộn. '
                         'Chênh lệch Train–OOF lịch sử tập trung vấn đề vào tổng quát hóa trên các fold đã dùng.')
    answer_d='Đang chờ độ bao phủ đầy đủ của kiểm tra acquisition.'
    subgroup_note = ''
    if len(robustness):
        whole=robustness[robustness.source_field.eq('all')]
        if not whole.empty:
            hardest=whole.loc[whole.mean_abs_delta.idxmax()]
            most_flips=whole.loc[whole.prediction_agreement.idxmin()]
            answer_d=(f'Thay đổi xác suất trung bình lớn nhất hiện quan sát là {hardest.mean_abs_delta:.3f} '
                      f'ở {hardest.model} với {hardest.scenario}, trên {int(hardest.n)} người. '
                      f'Tỷ lệ giữ nhãn thấp nhất là {percent(most_flips.prediction_agreement)}% '
                      f'ở {most_flips.model} với {most_flips.scenario}. '
                      'Kết quả giới hạn ở bốn biên độ đã khai báo và checkpoint đã fit.')
        subgroups = robustness[robustness.source_field.ne('all')]
        agreement_ranges = subgroups.groupby(['model', 'scenario', 'source_field']).prediction_agreement.agg(['size', 'min', 'max'])
        agreement_ranges = agreement_ranges[agreement_ranges['size'].ge(2)]
        if len(agreement_ranges):
            model, scenario, field = (agreement_ranges['max']-agreement_ranges['min']).idxmax()
            group = subgroups[subgroups.model.eq(model)&subgroups.scenario.eq(scenario)&subgroups.source_field.eq(field)]
            low, high = group.loc[group.prediction_agreement.idxmin()], group.loc[group.prediction_agreement.idxmax()]
            subgroup_note = (f'\n\nKhoảng tỷ lệ giữ nhãn rộng nhất giữa các nguồn đủ cỡ mẫu xuất hiện ở {model} với {scenario} '
                             f'theo {field}, từ {percent(low.prediction_agreement)}% (n={int(low.n)}) đến '
                             f'{percent(high.prediction_agreement)}% (n={int(high.n)}). Đây là so sánh mô tả giữa '
                             'các phân nhóm có thể khác nhau về cơ cấu nhãn và tín hiệu ban đầu.')
    body=f'''# DiaGraMo · Biểu diễn vận động và đối chứng confounding

Nghiên cứu dùng 258 người, nhãn `group` và sáu outer fold cố định. Báo cáo phân biệt dự đoán OOF, development và phép thử trên checkpoint đóng băng. [Phase trước](../temporal_preprocessing_source_audit/REPORT_VI.md) · [Kinematic LightGBM](../shortcut_audit_overnight/REPORT_VI.md) · [Data Audit V3](../data_audit_v3/EXECUTIVE_SUMMARY_VI.md)

{states}

## A. Kiểm định hoán vị điều kiện theo nguồn

Cùng feature matrix 258 × 1.036, cùng LightGBM gốc, cùng biên 215 Train/43 Test. Tái lập xác suất OOF quan sát với dung sai 10⁻¹². Với từng city hoặc site, dùng PCG64 `SeedSequence([42003, source_index, i])` để hoán vị nhãn độc lập trong từng ô nguồn × fold, giữ nguyên số người mỗi lớp trong từng ô. Mỗi lần fit lại sáu estimator và tính điểm với nhãn đã hoán vị trên Test tương ứng. Mọi hàng đặc trưng và ID giữ nguyên. Ô thuần một lớp chỉ có một cách gán. Khoảng null là phân vị 2,5–97,5% trong 99 lần lấy mẫu có hoàn lại. p đuôi trên dùng `(1 + số null ≥ observed) / 100`, báo cáo theo từng đối chiếu và chưa hiệu chỉnh nhiều phép thử. Phạm vi `mixed_sources` lọc nguồn có hai lớp. `within_source_pairs` tổng hợp AUC theo số cặp khác lớp trong mỗi nguồn.

{supp}

{a}

{linked(['PERMUTATION_NULL.csv','PERMUTATION_OBSERVED.csv','PERMUTATION_SUMMARY.csv','PERMUTATION_SITE_EXACT.csv','figures/source_conditioned_null.svg'])}

## B. Hội tụ, gradient và calibration Temporal

{b}

Đối chiếu Train dùng embedding và head của checkpoint đúng fold, nên là điểm in-sample. Gradient được tính lại trên head ở cuối fit trong chế độ eval. Learning curve T0 outer chỉ có BCE Train và gradient cuối update mỗi epoch. Các curve T0 development lịch sử có validation theo epoch. T1/T2 outer lưu checkpoint cuối, thiếu curve validation theo epoch. Để xem diễn biến hiện tại, chạy T2 trên split development cố định với 143 Train, 72 validation và 43 outer Test nằm ngoài lựa chọn. Chuẩn hóa fit trên 143 Train. Dev validation được dùng để chọn epoch cho C, còn outer labels chỉ tính điểm sau khi khóa lựa chọn. ECE-10 là sai lệch calibration tuyệt đối có trọng số trên 10 khoảng xác suất đều.

{linked(['TEMPORAL_FOLD_DIAGNOSTICS.csv','TEMPORAL_FOLD_VARIABILITY.csv','PREDICTION_DISTRIBUTION.csv','OOF_DECISION_CHANGES.csv','figures/historical_learning_curves.svg','figures/temporal_calibration.svg'])}

## C. Một biểu diễn raw + motor với backbone cố định

Motor-aware giữ cùng T2 timeline, 21 kênh và kiến trúc. Kênh 8–9 thay bằng velocity vector với median ba khoảng khi phát hiện một đỉnh cô lập, chỉ trong stroke hợp lệ. Kênh 11 dùng độ lớn acceleration từ các trung điểm thời gian, kênh 12 là curvature có dấu từ ba điểm. Giữ raw x, y, pressure, tốc độ theo từng mẫu, elapsed time, Δt, pen-up/down và masks. Không làm mượt quỹ đạo. Cấu hình chỉ có một ứng viên với 28 epoch đối xứng và chọn epoch có BCE nhỏ nhất trên inner validation. Ghi cả mốc cố định epoch 28.

{c}

{development}

{hold}

{phase_c}

{linked(['MOTOR_INPUT_FIDELITY.csv','DEVELOPMENT_CURVES.csv','DEVELOPMENT_SELECTION.csv','MOTOR_OUTER_DIAGNOSTIC.csv','MOTOR_OUTER_PAIRED.csv','figures/matched_development.svg'])}

## D. Acquisition robustness

Đối chiếu identity của mọi người với dự đoán đã lưu. Can thiệp từng yếu tố trước preprocessing, giữ checkpoint và chuẩn hóa Train nguyên trạng. Tịnh tiến +10/−10 đơn vị tọa độ nguồn. Tọa độ co 2% quanh điểm đầu. Thời gian affine tăng 0,5% quanh mốc đầu recording, giữ thứ tự và thời gian ngắt theo cùng tỷ lệ. Pressure co 2% quanh 0 và giữ các điểm 0. Audit ghi nhận median x-range theo recording khoảng 197 đơn vị, median Δt dương khoảng 0,005 đơn vị nguồn và áp lực trong [0, 8192]. Các biên độ nhỏ được khóa như phép thử độ nhạy. Hiệu chuẩn và biến thiên thiết bị thực vẫn cần log theo phiên. Với từng can thiệp, dựng lại toàn bộ đạo hàm, patch, mask và metadata. Bảng phân nhóm áp dụng n ≥10, với AUC/F1 hai lớp khi mỗi lớp có ít nhất năm người. Motor-aware và T2 development dùng cùng 43 người outer với checkpoint đã chọn ở C. T0/T2 lịch sử dùng đủ sáu outer fold. [Phân bố acquisition gốc](../data_audit_v3/PHASE_D_REPORT_VI.md)

{d}{subgroup_note}{fidelity}

{linked(['ACQUISITION_ROBUSTNESS.csv','ACQUISITION_MOTION_FIDELITY.csv','figures/acquisition_robustness.svg'])}

## E. Quyết định nghiên cứu và giới hạn

1. **Kinematic và liên hệ nguồn–nhãn.** {answer_a}
2. **Training Temporal.** {answer_b}
3. **Motor-aware.** {phase_c}
4. **Robustness.** {answer_d}
5. **Phần chưa xác định.** Thiếu overlap giới hạn phép suy luận điều kiện. Vai trò thiết bị, cơ chế shortcut, nhân quả và tổng quát hóa độc lập theo nguồn cần cohort đa nguồn có đủ hai nhãn, metadata thu thập theo phiên và đối chứng lặp lại. Những so sánh ở C và D thuộc phạm vi thăm dò trên cohort đã được nghiên cứu trước.

Data Audit V3 ghi nhận Cramér V nguồn–nhãn là 0,947 theo city và 0,957 theo site. Source Probe lịch sử trên 109 người cùng group 0 và cùng city đạt Macro-F1 dự đoán site 33,46% từ quality features, 24,17% từ T0, 16,75% từ T1 và 12,89% từ T2. T0 và quality vượt bách phân vị 97,5 của đối chứng tương ứng trong phân tích đó. Hai can thiệp acquisition T4 lịch sử có phạm vi lớn hơn và từng làm đổi 108–109 trên 258 quyết định của T0. Ba phép đọc bổ sung nhau về độ lệch tuyển mẫu, thông tin nguồn trong embedding và độ nhạy đầu vào. [Source Probe lịch sử](../temporal_preprocessing_source_audit/SOURCE_PROBE_VALIDATION.csv) · [Acquisition T4 lịch sử](../temporal_preprocessing_source_audit/GROUP_DECISION_SENSITIVITY.csv)

## Tái lập

Chạy từ thư mục gốc với môi trường `.venv` của dự án. Cần raw SVC, split gốc, feature matrix và checkpoint/embedding của các fit lịch sử. Nếu checkout thiếu cache và checkpoint chưa theo dõi bằng Git, khôi phục chúng theo [hướng dẫn phase trước](../temporal_preprocessing_source_audit/REPRODUCE.md) trước khi chạy. Phase A và kiểm toán B lịch sử chạy bằng CPU. Development và D dùng CUDA.

```powershell
.venv\\Scripts\\python.exe scripts/motor_representation_confounds/run_phase3.py full
```

Lệnh trên tiếp tục từ checkpoint khi chạy lại. Chế độ `outputs` chỉ tổng hợp artifact hiện có. Checkpoint, dữ liệu resume và OOF theo người nằm trong `data/derived/motor_representation_confounds/`. Bảng trong `results/` chỉ chứa kết quả tổng hợp. [Trạng thái và lệnh chạy lại](RUN_STATUS.json)
'''
    path=OUT/'REPORT_VI.md'
    temporary=path.with_suffix('.tmp')
    temporary.write_text(body,encoding='utf8')
    temporary.replace(path)


if __name__=='__main__':
    main()
