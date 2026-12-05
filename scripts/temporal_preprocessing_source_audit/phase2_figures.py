"""Vietnamese figures for the retraining, strict probes and stroke-level audits."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from common import OUT, ROOT, cohort
from figures import BLUE, GRAY, ORANGE, save
from raw_temporal_common import recording_map
from signals import bounds, transform


def retraining():
    metrics = pd.read_csv(OUT/'RETRAINED_MODEL_METRICS.csv').set_index('experiment')
    pairs = pd.read_csv(OUT/'RETRAINED_PAIRED_COMPARISON.csv')
    pairs = pairs[pairs.source.eq('all') & pairs.metric.eq('f1_macro')]
    fig, ax = plt.subplots(figsize=(7.9, 3.4), layout='constrained')
    for i, name in enumerate(('T0', 'T1', 'T2')):
        row = metrics.loc[name]
        if row.folds:
            value = 100*row.f1_macro
            ax.scatter(value, i, color=BLUE, s=55, zorder=3)
            ax.annotate(f'{value:.2f}%  ({row.folds}/6, n={row.n})', (value, i), va='center',
                        xytext=(7, 0), textcoords='offset points', fontsize=9)
        else:
            ax.text(1, i, 'Đang chờ dự đoán Test', ha='left', va='center', color=GRAY)
        match = pairs[pairs.experiment.eq(name) & pairs.reference.eq('T0')]
        if len(match):
            ax.scatter(100*match.reference_value.iloc[0], i+.18, color=GRAY, marker='x', s=48)
    ax.set(yticks=range(3), yticklabels=['T0 · lịch sử', 'T1 · timestamp', 'T2 · resampling'],
           ylim=(2.4, -.4), xlim=(0, 100), xlabel='Macro-F1 (%)', title='Cùng giao thức huấn luyện Temporal')
    ax.grid(axis='x', alpha=.25)
    fig.legend(handles=[Line2D([], [], marker='x', color=GRAY, linestyle='None', label='T0 trên đúng người của biến thể')],
               loc='outside lower center', fontsize=9)
    save(fig, 'retrained_temporal_macro_f1')

    fig, ax = plt.subplots(figsize=(8, 3.5), layout='constrained')
    for i, (name, ref) in enumerate([('T1','T0'), ('T2','T0'), ('T2','T1')]):
        match = pairs[pairs.experiment.eq(name) & pairs.reference.eq(ref)]
        if match.empty:
            ax.text(.02, i, 'Đang chờ cặp dự đoán', transform=ax.get_yaxis_transform(), va='center', color=GRAY)
            continue
        row = match.iloc[0]
        ax.hlines(i, 100*row.low95, 100*row.high95, color=BLUE, linewidth=2)
        ax.scatter(100*row.delta, i, color=BLUE, zorder=3)
        ax.annotate(f'{row.folds}/6 fold · n={row.n}', (100*row.delta, i), xytext=(0, 11),
                    ha='center', textcoords='offset points', fontsize=9)
    ax.axvline(0, linewidth=1, linestyle='--', color=GRAY)
    ax.set(yticks=range(3), yticklabels=['T1 so với T0', 'T2 so với T0', 'T2 so với T1'],
           ylim=(2.5, -.5), xlabel='Chênh Macro-F1 (điểm %)', title='Bootstrap ghép theo người · CI 95%')
    ax.grid(axis='x', alpha=.25)
    save(fig, 'retrained_temporal_paired_ci')


def probe():
    path = OUT/'SOURCE_PROBE_VALIDATION.csv'
    if not path.is_file():
        return
    rows = pd.read_csv(path, dtype={'group': str})
    rows = rows[rows.fold.eq('pooled') & rows.status.eq('complete')]
    panels = [('id_city', 'all', 'City · toàn cohort'), ('id_school_ppp', 'all', 'Site · toàn cohort'),
              ('id_school_ppp', '0', 'Site · group 0 tại City 1'),
              ('id_city', '1', 'City · group 1'), ('id_school_ppp', '1', 'Site · group 1')]
    names = [name for name in ['quality','T0','T1','T2'] if name in rows.representation.values]
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.9), layout='constrained', sharex=True)
    for ax, (target, group, title) in zip(axes.flat, panels):
        table = rows[rows.target.eq(target) & rows.group.eq(group)]
        for i, name in enumerate(names):
            part = table[table.representation.eq(name)].set_index('method')
            if part.empty:
                continue
            null = part.loc['permuted_feature_alignment']
            ax.hlines(i, 100*null.f1_macro_null_low95, 100*null.f1_macro_null_high95, linewidth=3, color=ORANGE)
            ax.scatter(100*part.loc['logistic','f1_macro'], i, color=BLUE, zorder=3)
            ax.scatter(100*part.loc['train_majority','f1_macro'], i, color=GRAY, marker='x', zorder=3)
        ax.set(title=title, yticks=range(len(names)), yticklabels=names, ylim=(len(names)-.5, -.5))
        ax.grid(axis='x', alpha=.2)
    axes[-1,-1].set_axis_off()
    handles = [Line2D([], [], marker='o', color=BLUE, linestyle='None', label='Probe'),
               Line2D([], [], marker='x', color=GRAY, linestyle='None', label='Đa số Train'),
               Line2D([], [], color=ORANGE, lw=3, label='95% phân bố hoán vị')]
    axes[-1,-1].legend(handles=handles, loc='center', frameon=False)
    fig.supxlabel('Macro-F1 ngoài fold (%)')
    save(fig, 'source_probe_validation')


def signal_examples():
    plan = ('dictation', 'lower-loops-precise', 'small-spiral-fast')
    _, _, schema, _, _ = cohort()
    inventory = pd.read_csv(ROOT/'results/raw_temporal/audit/prepared_inventory.csv')
    fig, axes = plt.subplots(3, 3, figsize=(13, 7), layout='constrained')
    styles = [('raw', GRAY, ':'), ('T1', BLUE, '--'), ('T2', '#00836c', '-.'), ('T3', ORANGE, '-')]
    for row, task in enumerate(plan):
        ordered = inventory[inventory.task.eq(task)].sort_values(['raw_samples','participant_id'])
        pid = ordered.iloc[(len(ordered)-1)//2].participant_id
        record = recording_map(pid, schema['tasks'])[0][task][1]
        _, pre_t1 = transform(record, 'T1')
        contact = [(a,b) for a,b in bounds(pre_t1['boundary']) if pre_t1['pen'][a] == 1]
        a,b = max(contact, key=lambda s: (record['time'][s[1]-1]-record['time'][s[0]], -s[0]))
        begin, end = record['time'][a], record['time'][b-1]
        for variant, color, style in styles:
            raw, pre = transform(record, 'T0' if variant == 'raw' else variant)
            if variant != 'raw':
                a,b = next((a,b) for a,b in bounds(pre['boundary']) if raw['time'][a] == begin
                           and raw['time'][b-1] == end and pre['pen'][a] == 1)
            else:
                a,b = max(contact, key=lambda s: (record['time'][s[1]-1]-record['time'][s[0]], -s[0]))
            t = raw['time'][a:b]-begin
            use = t <= min(1, end-begin)
            accel = np.linalg.norm(pre['physical'][a:b, 11:13], axis=1)
            accel[:2] = np.nan
            values = [raw['x'][a:b]-raw['x'][a], raw['pressure'][a:b], accel]
            for ax, val in zip(axes[row], values):
                ax.plot(t[use]*1000, val[use], color=color, linestyle=style, linewidth=1.2, label=variant)
        axes[row,0].set_ylabel(task)
        for ax in axes[row]:
            ax.grid(alpha=.2)
    for ax, title in zip(axes[0], ['x tương đối (đơn vị nguồn)', 'Áp lực (đơn vị nguồn)', 'Độ lớn gia tốc']):
        ax.set_title(title)
    for ax in axes[-1]:
        ax.set_xlabel('Thời gian từ đầu stroke (ms theo quy ước giây nguồn)')
    fig.legend(handles=[Line2D([], [], color=color, linestyle=line, label=name) for name,color,line in styles],
               loc='outside lower center', ncol=4)
    save(fig, 'representative_strokes')


def main():
    retraining()
    probe()
    if not (OUT/'figures'/'representative_strokes.svg').is_file():
        signal_examples()


if __name__ == '__main__':
    main()
