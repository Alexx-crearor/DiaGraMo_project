"""Shared cohort and aggregate artifacts for the HiMEX-DG study."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
LOCAL = ROOT / 'data/derived/himex_dg'
OUT = ROOT / 'results/himex_dg'
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.append(str(LOCAL / 'deps'))

import numpy as np
import pandas as pd
from raw_temporal_v2_common import write
from shortcut_audit.core import inputs, bootstrap_f1


def csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    pd.DataFrame(rows).to_csv(temporary, index=False)
    temporary.replace(path)


def boot_auc(y, p, index):
    order = np.argsort(p, kind='stable')
    n = len(y)
    counts = np.bincount((index+n*np.arange(len(index))[:, None]).ravel(), minlength=n*len(index))
    counts = counts.reshape(len(index), n)[:, order]
    starts = np.r_[0, np.flatnonzero(np.diff(p[order]))+1]
    pos = np.add.reduceat(counts*y[order], starts, axis=1)
    neg = np.add.reduceat(counts*(1-y[order]), starts, axis=1)
    return (pos*(neg.cumsum(axis=1)-.5*neg)).sum(axis=1)/(pos.sum(axis=1)*neg.sum(axis=1))


def measures(y, p, hard):
    return {key: float(values[0]) for key, values in
            resampled(y, p, hard, np.arange(len(y))[None, :]).items()}


def resampled(y, p, hard, index):
    labels = np.asarray(y)[index]
    matched = (np.asarray(hard) == y)[index]
    se = (matched * labels).sum(axis=1) / labels.sum(axis=1)
    sp = (matched * (1-labels)).sum(axis=1) / (1-labels).sum(axis=1)
    return dict(f1_macro=bootstrap_f1(y, hard, index), accuracy=matched.mean(axis=1),
                auc=boot_auc(np.asarray(y), np.asarray(p), index), sensitivity=se,
                specificity=sp, balanced_accuracy=(se+sp)/2)


def paired(y, folds, prob, hard, base, base_hard):
    rng = np.random.default_rng(42)
    groups = [np.flatnonzero((folds == f) & (y == k)) for f in np.unique(folds) for k in (0, 1)]
    index = np.concatenate([rng.choice(group, (5000, len(group)), replace=True) for group in groups], axis=1)
    reference = resampled(y, base, base_hard, index)
    observed = measures(y, prob, hard)
    ref = measures(y, base, base_hard)
    rows = []
    for key, values in resampled(y, prob, hard, index).items():
        low, high = np.quantile(values - reference[key], [.025, .975])
        rows.append(dict(metric=key, value=observed[key], reference=ref[key], delta=observed[key]-ref[key],
                         low95=low, high95=high, replicates=5000))
    return rows


def workbook(path, sheets):
    from openpyxl.styles import Font, PatternFill

    with pd.ExcelWriter(path, engine='openpyxl') as writer:
        for name, frame in sheets.items():
            frame.to_excel(writer, sheet_name=name, index=False)
            sheet = writer.sheets[name]
            sheet.freeze_panes = 'B2'
            sheet.auto_filter.ref = sheet.dimensions
            for column in sheet.columns:
                sheet.column_dimensions[column[0].column_letter].width = min(48, max(13, len(str(column[0].value))+3))
                for cell in column:
                    cell.font = Font(name='Arial', bold=cell.row == 1, color='FFFFFF' if cell.row == 1 else '152B3D')
                    if cell.row == 1:
                        cell.fill = PatternFill('solid', fgColor='233F59')
                    elif isinstance(cell.value, float):
                        cell.number_format = '0.0000'
