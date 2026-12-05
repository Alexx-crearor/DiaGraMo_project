"""Paths and atomic outputs for the isolated DiaGraMo study."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts')]

import pandas as pd
from raw_temporal_common import cohort, sha
from shortcut_audit.core import align, write

NAME = 'temporal_preprocessing_source_audit'
OUT = ROOT / 'results' / NAME
LOCAL = ROOT / 'data' / 'derived' / NAME
AUDIT = ROOT / 'results/data_audit_v3'
LITE = ROOT / 'results/raw_temporal_v2/phase4_lite'
CONFIG = ROOT / 'configs/raw_temporal_v2/phase4_lite.json'


def csv(path, rows, columns=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    pd.DataFrame(rows, columns=columns).to_csv(temporary, index=False)
    temporary.replace(path)


def sources(ids, y, folds):
    frame = align(pd.read_csv(AUDIT / 'audit_cohort.csv'), ids)
    assert frame.label.eq(y).all() and frame.fold.eq(folds).all()
    return frame[['id_city', 'id_school_ppp']]
