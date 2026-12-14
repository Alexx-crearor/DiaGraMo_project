"""Locked splits and aggregate artifacts for Temporal engineering."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'results/temporal_engineering'
LOCAL = ROOT / 'data/derived/temporal_engineering'
sys.path[:0] = [str(ROOT / p) for p in ('scripts/kinematic_engineering', 'scripts/advanced_signal', 'scripts', 'src')]
import support
from support import cohort, csv, groups, np, paired, pd, scores, sha, signature, write
from advanced_signal.shared import checkpoint as save_checkpoint


def historical():
    data, _ = cohort()
    temporal = ROOT / 'results/raw_temporal_v2/phase4_lite/fits'
    t2 = ROOT / 'data/derived/temporal_preprocessing_source_audit/fits/T2'
    sources = {
        'T0': [temporal / f'stroke_transformer_fold{i}/oof_predictions.csv' for i in range(6)],
        'T2': [t2 / f'fold{i}/oof.csv' for i in range(6)],
        'Duration-aware': [temporal / f'duration_fold{i}/oof_predictions.csv' for i in range(6)],
    }
    output = {}
    for name, paths in sources.items():
        frame = pd.concat([pd.read_csv(path) for path in paths]).set_index('participant_id')
        assert len(frame) == 258 and frame.index.is_unique
        frame = frame.loc[data['ids']]
        np.testing.assert_array_equal(frame.fold, data['fold'])
        np.testing.assert_array_equal(frame.label, data['y'])
        output[name] = frame.probability.to_numpy()
    return output


def fold_checkpoint(phase, key, stamp, compute):
    path = LOCAL / phase / f'{key}.json'
    if path.is_file():
        import json
        record = json.loads(path.read_text())
        assert record['signature'] == stamp, path
        return record['data']
    result = compute()
    write(path, dict(signature=stamp, data=result))
    return result


def collect(records):
    output = {}
    for fold, record in enumerate(records):
        _, test, _ = groups(fold)
        for name, probability in record.items():
            output.setdefault(name, np.full(258, np.nan))[test] = probability
    return output


def publish(phase, models, extra, narrative, use_historical=True):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    support.RESULT, support.PRIVATE = OUT, LOCAL
    reference = historical()
    models = {**reference, **models} if use_historical else models
    data, _ = cohort()
    tables, errors = [], []
    for name, p in models.items():
        for refname, base in reference.items():
            tables.extend(dict(model=name, reference_model=refname, **r) for r in
                          paired(data['y'], data['fold'], p, p > .5, base, base > .5))
            hit, refhit = (p > .5) == data['y'], (base > .5) == data['y']
            errors.append(dict(model=name, reference_model=refname, corrected=int((hit & ~refhit).sum()),
                               regressed=int((~hit & refhit).sum()), both_wrong=int((~hit & ~refhit).sum())))
    result = support.export(phase, models, dict(vs_Temporal=tables, Temporal_errors=errors, **extra))
    out = OUT / phase
    curve = result.get('Learning_curves')
    if curve is not None:
        phase_view = dict(D1='diagnostics', D2='tuning', D3_Representation='finalists', D4='ssl_inner', D5='coverage')
        view = curve.loc[curve.kind.eq(phase_view[phase])] if phase in phase_view else curve
        if not view.empty:
            fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout='constrained')
            for name, rows in view.groupby('model'):
                avg = rows.groupby('epoch').mean(numeric_only=True)
                for field, style in [('train_loss', ':'), ('validation_loss', '-')]:
                    if field in avg:
                        axes[0].plot(avg.index, avg[field], linestyle=style, label=f'{name} {field}')
                axes[1].plot(avg.index, avg.grad_norm, label=name)
            axes[0].set(xlabel='Epoch', ylabel='Loss')
            axes[1].set(xlabel='Epoch', ylabel='Pre-clip gradient norm')
            for ax in axes:
                ax.legend(fontsize=7)
            fig.savefig(out / 'learning_curves.png', dpi=160)
            plt.close(fig)
    pretraining = result.get('Pretraining_curves')
    if pretraining is not None:
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout='constrained')
        for ax, (objective, rows) in zip(axes, pretraining.groupby('objective')):
            average = rows.groupby('epoch').mean(numeric_only=True)
            ax.plot(average.index, average.loss, marker='o', label='Train SSL objective')
            baseline = average.normalized_zero_baseline
            if baseline.notna().any():
                ax.plot(average.index, baseline, linestyle='--', label='Zero reconstruction')
            ax.set(title=objective, xlabel='Epoch', ylabel='Train loss')
            ax.legend()
        fig.savefig(out / 'pretraining_curves.png', dpi=160)
        plt.close(fig)
    rows = ['| Mô hình | Macro-F1 | ROC-AUC |', '| --- | ---: | ---: |']
    rows.extend(f'| {r.model} | {r.f1_macro:.2%} | {r.auc:.2%} |' for r in result['OOF'].itertuples())
    (out / 'REPORT_VI.md').write_text(
        '# DiaGraMo · ' + phase + '\n\n' + narrative + '\n\n' + '\n'.join(rows) +
        '\n\nCohort 258 người và sáu fold lịch sử. Ngưỡng 0,5. CI bootstrap ghép cặp theo fold × nhãn với 5.000 mẫu, điều kiện trên dự đoán đã fit. Audit nguồn chỉ có phạm vi ở các nguồn có hai nhãn.\n\n' +
        f'[Excel]({phase}.xlsx) · [CI theo Temporal](vs_Temporal.csv) · [Source audit](Source_audit.csv) · [Error complementarity](Temporal_errors.csv) · [OOF](oof.png)\n', encoding='utf8')
    write(out / 'RUN_STATUS.json', dict(status='COMPLETED', n=258, folds=6))
