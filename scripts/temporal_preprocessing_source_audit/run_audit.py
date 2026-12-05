"""Resume the complete study, or refresh aggregate deliverables from saved folds."""
import argparse
from pathlib import Path
import subprocess
import sys

from common import LOCAL, OUT, csv, write
from evaluation import VARIANTS
from signals import RAW_VARIANTS

HERE = Path(__file__).resolve().parent
DESIGNS = {
    'T0': ('historical checkpoint and OOF', 'Original 21 channels, pen changes and original clock-quality cuts'),
    'T1': ('timestamp quality', 'Raw events and endpoints; 0.0001–0.040 valid intervals; midpoint acceleration'),
    'T2': ('resampling', 'T1 plus independent 0.005 contact grid, true endpoints, unchanged pen-up, no interpolation across cuts'),
    'T3': ('smoothing', 'T1 plus one three-point time-aware filter on contact x/y/pressure; T1 is no-smoothing control'),
    'T4_clock': ('clock family', 'Ordinal differences, pen-only cuts, no elapsed/interval/clock flags, ordinal relation clock'),
    'T4_motion': ('derived motion channels', 'Neutralize channels 8:15 including velocity/acceleration validity; preserve clock and original structure'),
    'T4_scale': ('pressure and XY scale', 'Neutral pressure; task-local XY RMS radius before channel derivatives and segment centroids'),
    'T4_metadata': ('relative temporal metadata', 'Neutralize segment start/end/duration input; preserve sample clock, spatial relation and membership'),
}


def run(script, *args):
    subprocess.run([sys.executable, str(HERE / (script + '.py')), *map(str, args)], check=True)


def outputs():
    csv(OUT / 'PREPROCESSING_ABLATION.csv', [dict(experiment=name, intervention=group, signal_contract=detail,
                                                 reference='T1' if name in ('T2', 'T3') else 'historical_T0',
                                                 fixed_epochs=28, participants=258, folds=6)
                                            for name, (group, detail) in DESIGNS.items()])
    run('evaluation')
    run('diagnostics')
    run('figures')
    run('report')


def main(args):
    if args.stage == 'outputs':
        outputs()
        return
    stage = 'source'
    try:
        write(LOCAL / 'pipeline_status.json', dict(status='running', mode=args.stage))
        print('SOURCE AUDIT', flush=True)
        if not (LOCAL / 'source_status.json').is_file():
            run('source')
        stage = 'cache'
        run('cache', *RAW_VARIANTS, '--workers', args.workers)
        stage = 'replay'
        if args.stage in ('diagnostic', 'full'):
            run('temporal', 'replay', *VARIANTS)
        stage = 'fit'
        if args.stage in ('fit', 'full'):
            budget = ['--minutes', args.minutes] if args.minutes is not None else []
            run('temporal', 'fit', *VARIANTS[1:], *budget)
        stage = 'probe'
        run('temporal', 'replay', 'T0')
        run('source', '--embedding')
        write(LOCAL / 'pipeline_status.json', dict(status='returned', mode=args.stage))
    except (RuntimeError, subprocess.CalledProcessError, OSError) as error:
        write(LOCAL / 'pipeline_status.json', dict(status='failed', stage=stage, error=str(error)))
        raise
    finally:
        outputs()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['diagnostic', 'fit', 'full', 'outputs'])
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--minutes', type=float, help='Optional budget for the fit stage only')
    main(parser.parse_args())
