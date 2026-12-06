"""Phase 3 paths, locked cohort, and atomic result writers."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.extend([str(ROOT/'scripts'), str(ROOT/'src')])
sys.path.insert(1, str(ROOT/'scripts/temporal_preprocessing_source_audit'))

from temporal_preprocessing_source_audit.common import AUDIT, LITE, cohort, csv, sha, sources, write

OUT = ROOT/'results/motor_representation_confounds'
LOCAL = ROOT/'data/derived/motor_representation_confounds'
PREVIOUS = ROOT/'results/temporal_preprocessing_source_audit'
PRIOR_LOCAL = ROOT/'data/derived/temporal_preprocessing_source_audit'
