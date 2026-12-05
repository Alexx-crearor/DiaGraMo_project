"""Export aggregate scientific figures as PNG and SVG."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from common import AUDIT, OUT
from diagnostics import synthetic
from evaluation import VARIANTS
from signals import bounds, transform

BLUE, ORANGE, GRAY = '#0072B2', '#C55313', '#575C62'
LABELS = {'T0': 'T0 · gốc', 'T1': 'T1 · timestamp', 'T2': 'T2 · lấy mẫu lại', 'T3': 'T3 · làm mượt',
          'T4_clock': 'T4 · đồng hồ', 'T4_motion': 'T4 · đạo hàm', 'T4_scale': 'T4 · thang đo',
          'T4_metadata': 'T4 · metadata'}


def save(fig, name):
    path = OUT / 'figures'
    path.mkdir(exist_ok=True)
    for extension in ['png', 'svg']:
        fig.savefig(path / f'{name}.{extension}', dpi=180, facecolor='white')
    plt.close(fig)


def experiments():
    frame = pd.read_csv(OUT / 'EXPERIMENT_METRICS.csv')
    paired = pd.read_csv(OUT / 'PAIRED_COMPARISON.csv')
    fig, ax = plt.subplots(figsize=(8.5, 4.8), layout='constrained')
    modes = [('fixed_recipe', -.13, BLUE, 'o', 'Cùng quy trình huấn luyện'),
             ('frozen_input_stress', .13, ORANGE, 'D', 'T0 đóng băng, thay đầu vào')]
    for mode, offset, color, marker, title in modes:
        subset = frame[frame['mode'].eq(mode)].set_index('experiment')
        for i, name in enumerate(VARIANTS):
            if name not in subset.index:
                continue
            row = subset.loc[name]
            if row['folds']:
                ax.scatter(100*row.f1_macro, i+offset, color=color, marker=marker, s=40)
                ax.annotate(f'{100*row.f1_macro:.1f}  ({int(row.folds)}/6)',
                            (100*row.f1_macro, i+offset), xytext=(7, 0), textcoords='offset points', va='center', fontsize=8)
    pending = frame[(frame['mode'].eq('fixed_recipe')) & frame.folds.eq(0)].experiment
    for i, name in enumerate(VARIANTS):
        if name in pending.values:
            ax.text(1, i-.13, 'đang chờ OOF', fontsize=8, va='center', color=GRAY)
    ax.set(yticks=range(len(VARIANTS)), yticklabels=[LABELS[name] for name in VARIANTS], xlim=(0, 100),
           xlabel='Macro-F1 OOF (%)   ·   Số fold trong ngoặc', title='Hiệu năng Temporal theo phép biến đổi')
    ax.invert_yaxis()
    fig.legend(handles=[Line2D([], [], color=color, marker=mark, linestyle='None', label=label)
                        for _, _, color, mark, label in modes], loc='outside lower center', ncol=2, fontsize=9)
    ax.grid(axis='x', alpha=.25)
    save(fig, 'temporal_macro_f1')

    fig, ax = plt.subplots(figsize=(8.5, 4.7), layout='constrained')
    data = paired[paired.metric.eq('f1_macro') & paired.source.eq('all') & paired.reference.eq('T0')]
    for mode, offset, color, marker, _ in modes:
        for row in data[data['mode'].eq(mode)].itertuples():
            i = VARIANTS.index(row.experiment)-1 + offset
            ax.hlines(i, 100*row.low95, 100*row.high95, color=color, linewidth=2)
            ax.scatter(100*row.delta, i, color=color, marker=marker)
    if data.empty:
        ax.text(.5, .5, 'Chưa có dự đoán ghép cặp cho biến thể', transform=ax.transAxes, ha='center', color=GRAY)
    ax.axvline(0, color=GRAY, linestyle='--', linewidth=1)
    ax.set(yticks=range(len(VARIANTS)-1), yticklabels=[LABELS[name] for name in VARIANTS[1:]],
           ylim=(len(VARIANTS)-1.5, -.5), xlabel='Chênh Macro-F1 với T0 (điểm %)',
           title='CI 95% bootstrap ghép cặp theo người tham gia')
    fig.legend(handles=[Line2D([], [], color=color, marker=mark, linestyle='None', label=label)
                        for _, _, color, mark, label in modes], loc='outside lower center', ncol=2, fontsize=9)
    ax.grid(axis='x', alpha=.25)
    save(fig, 'paired_confidence_intervals')


def source():
    data = pd.read_csv(OUT / 'SOURCE_PROBE_RESULTS.csv', dtype={'group': str, 'fold': str})
    data = data[data.group.eq('all') & data.fold.eq('pooled') & data.status.eq('completed')]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), layout='constrained', sharey=True)
    selected = [('S1', 'quality', 'raw', 'logistic', 'S1 · số gốc', BLUE, 'o'),
                ('S1', 'quality', 'rounded_time_pruned', 'logistic', 'S1 · tròn/lọc', BLUE, 's'),
                ('S1', 'quality', 'raw', 'train_prior', 'Prior Train', GRAY, 'x')]
    selected.extend(('S2', n, 'embedding', 'logistic', f'S2 · {n}', ORANGE, 'D') for n in VARIANTS
                    if n in data.representation.values)
    xmax = min(100, max(20, 5*np.ceil((100*data.f1_macro.max()+4)/5)))
    for ax, target, title in zip(axes, ['id_city', 'id_school_ppp'], ['City', 'School/site']):
        for index, (stage, rep, variant, method, label, color, marker) in enumerate(selected):
            part = data[(data.target == target) & (data.stage == stage) & (data.representation == rep) &
                        (data.variant == variant) & (data.method == method)]
            if not part.empty:
                value = 100*part.iloc[0].f1_macro
                ax.scatter(value, index, color=color, marker=marker, s=54)
                ax.annotate(f'{value:.1f}', (value, index), xytext=(6, 0), textcoords='offset points',
                            va='center', fontsize=8)
        ax.set(xlabel='Macro-F1 OOF (%)', title=title, xlim=(0, xmax), yticks=np.arange(len(selected)),
               yticklabels=[row[4] for row in selected], ylim=(len(selected)-.5, -.5))
        ax.grid(axis='x', alpha=.25)
    save(fig, 'source_prediction')


def acquisition():
    data = pd.read_csv(AUDIT / 'sensor_quality_by_participant.csv', float_precision='round_trip')
    data = data[data.included]
    names = data.id_city.value_counts().index.tolist()
    parts = [data[data.id_city.eq(city)] for city in names]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), layout='constrained')
    features = [('duplicate_dt_fraction', 'Δt trùng (%)'), ('pressure_max', 'Áp lực tối đa (đơn vị gốc)'),
                ('azimuth_std', 'Độ lệch chuẩn azimuth (đơn vị gốc)'),
                ('median_dt_positive', '(Δt trung vị − 0,005) × 10¹⁵')]
    for ax, (key, title) in zip(axes.flat, features):
        values = [part[key].dropna().to_numpy() for part in parts]
        if key == 'median_dt_positive':
            values = [(v-.005)*1e15 for v in values]
        if key == 'duplicate_dt_fraction':
            values = [v*100 for v in values]
        ax.boxplot(values, showfliers=True, medianprops={'color': ORANGE}, boxprops={'color': BLUE})
        ax.set(xticks=np.arange(1, len(names)+1),
               xticklabels=[f'{n}\n{len(p)}' for n, p in zip(names, parts)], ylabel=title)
        ax.tick_params(axis='x', labelrotation=40, labelsize=8)
        ax.grid(axis='y', alpha=.2)
    fig.suptitle('Phân bố theo city · Mỗi quan sát là một người tham gia')
    save(fig, 'acquisition_distributions')


def signal_example():
    record = synthetic()
    fig, axes = plt.subplots(3, 1, figsize=(9, 6), layout='constrained', sharex=True)
    for ax, name, color, marker in zip(axes, ['T1', 'T2', 'T3'], [GRAY, BLUE, ORANGE], ['o', 's', '^']):
        raw, pre = transform(record, name)
        if name != 'T1':
            ax.scatter(record['time']*1000, record['x'], color='#888888', alpha=.50, s=10, label='Mẫu gốc')
        for a, b in bounds(pre['boundary']):
            t = raw['time'][a:b]*1000
            ax.plot(t, raw['x'][a:b], color=color, marker=marker, markersize=2.8)
            if a:
                ax.axvline(t[0], color=GRAY, linestyle=':', linewidth=.7)
            if not raw['pen_status'][a]:
                ax.axvspan(t[0], t[-1], color='#8DD3C7', alpha=.35)
        ax.set(ylabel='Tọa độ x', title={'T1': 'T1 · mẫu gốc với ranh giới T1', 'T2': 'T2 · lưới 0,005',
                                          'T3': 'T3 · bộ lọc 3 điểm'}[name])
        if name != 'T1':
            ax.legend(loc='upper right', fontsize=8)
    axes[-1].set_xlabel('Thời gian quy đổi theo quy ước giây (ms) · Màu nền chỉ đoạn nhấc bút')
    save(fig, 'synthetic_signal')


if __name__ == '__main__':
    experiments()
    source()
    acquisition()
    signal_example()
