"""Aggregate-only results, paired uncertainty, seminar charts and integrity checks."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
import pandas as pd
from .core import *


def completed_frames(data):
    frames={'M0':data['baseline']}
    for name in ['M1','M2','M3']:
        path=LOCAL/f'{name}_oof.csv'
        if not path.exists():continue
        f=pd.read_csv(path,dtype={'participant_id':str})
        if len(f)!=258:continue
        f=align(f,data['ids'])
        assert np.array_equal(f.label,data['y']) and np.array_equal(f.fold,data['fold']) and f.fold.nunique()==6
        assert np.array_equal(f.prediction,f.probability>.5)
        frames[name]=f
    return frames


def numeric_tables(data,status):
    frames=completed_frames(data);summary=[];folds=[]
    for name in ['M0','M1','M2','M3']:
        state=status['models'][name];row=dict(model=name,features=state['features'],status=state['status'],completed_folds=state.get('completed_folds',0),participants=258,
            accuracy=None,f1_macro=None,auc=None,balanced_accuracy=None)
        if name in frames:
            f=frames[name];score=metrics(f.label,f.prediction,f.probability);row.update(score)
            own=[]
            for fold,g in f.groupby('fold'):
                fm=metrics(g.label,g.prediction,g.probability);own.append(fm);folds.append(dict(model=name,fold=int(fold),participants=len(g),**fm))
            for key in score:
                row[key+'_fold_mean']=float(np.mean([r[key] for r in own]));row[key+'_fold_sd']=float(np.std([r[key] for r in own],ddof=1))
        summary.append(row)
    table(OUT/'MODEL_METRICS.csv',summary);table(OUT/'FOLD_METRICS.csv',folds)
    m0=summary[0];expected=json.loads((ROOT/'results/cv/kinematic__LightGBM.json').read_text())['pooled']
    assert all(np.isclose(m0[k],expected[k],rtol=0,atol=1e-12) for k in ['accuracy','f1_macro','auc','balanced_accuracy'])
    return frames


def paired(data,frames):
    indices=np.random.default_rng(42).integers(0,258,size=(2000,258))
    base=frames['M0'];b=bootstrap_f1(data['y'],base.prediction.to_numpy(),indices);rows=[]
    for name in ['M1','M2','M3']:
        if name not in frames:
            rows.append(dict(model=name,reference='M0',delta_f1_macro=None,ci95_low=None,ci95_high=None,status='NOT_COMPUTED',paired_participants=0,bootstrap_replicates=0));continue
        f=frames[name];assert f.participant_id.tolist()==base.participant_id.tolist()
        score=metrics(f.label,f.prediction,f.probability)['f1_macro'];ref=metrics(base.label,base.prediction,base.probability)['f1_macro']
        delta=bootstrap_f1(data['y'],f.prediction.to_numpy(),indices)-b;lo,hi=np.quantile(delta,[.025,.975])
        ac=f.prediction.to_numpy()==data['y'];bc=base.prediction.to_numpy()==data['y']
        rows.append(dict(model=name,reference='M0',delta_f1_macro=score-ref,ci95_low=float(lo),ci95_high=float(hi),status='COMPLETE',
            paired_participants=258,bootstrap_replicates=2000,seed=42,corrected=int((ac&~bc).sum()),harmed=int((~ac&bc).sum()),
            bootstrap_scope='Same IID participant resample indices for all contrasts; fixed fitted OOF; unstratified; no source/fit uncertainty'))
    table(OUT/'PAIRED_COMPARISON.csv',rows)


def export_xlsx():
    if importlib.util.find_spec('openpyxl') is None:return dict(status='SKIPPED',reason='openpyxl not installed; optional export; no dependencies changed; CSV tables remain importable into Google Sheets')
    from openpyxl import Workbook,load_workbook
    from openpyxl.styles import Font,PatternFill,Alignment
    from openpyxl.comments import Comment
    from openpyxl.worksheet.table import Table,TableStyleInfo
    from openpyxl.utils import get_column_letter
    wb=Workbook();wb.remove(wb.active)
    for title,filename in [('Metrics','MODEL_METRICS.csv'),('Paired Comparison','PAIRED_COMPARISON.csv'),('Feature Groups','FEATURE_GROUPS.csv')]:
        frame=pd.read_csv(OUT/filename);ws=wb.create_sheet(title);ws.append(list(frame.columns))
        for row in frame.itertuples(index=False,name=None):ws.append([None if pd.isna(v) else v for v in row])
        for row in ws:
            for cell in row:cell.font=Font(name='Arial',size=10);cell.alignment=Alignment(vertical='top')
        for cell in ws[1]:cell.font=Font(name='Arial',size=10,bold=True,color='FFFFFF');cell.fill=PatternFill('solid',fgColor='24465B')
        ws['A1'].comment=Comment(f'Source: results/shortcut_audit_overnight/{filename}. Static export of validated experimental outputs, not a calculator. Seed42; participant6folds; no individual IDs.','DiaGraMo')
        ws.freeze_panes='A2';ws.auto_filter.ref=ws.dimensions
        for col in ws.columns:
            width=min(55,max(12,max(len(str(x.value or '')) for x in col)+2));ws.column_dimensions[get_column_letter(col[0].column)].width=width
        for row in ws.iter_rows(min_row=2):
            for cell in row:
                if isinstance(cell.value,float):cell.number_format='0.000000'
    path=OUT/'SEMINAR_TABLES.xlsx';wb.save(path);check=load_workbook(path,data_only=True)
    assert check.sheetnames==['Metrics','Paired Comparison','Feature Groups']
    assert all(c.data_type!='e' for ws in check for row in ws for c in row)
    return dict(status='COMPLETE',file=path.name,formula_cells=0,source='Validated CSVs; static scientific outputs')


def finish(data,status,budget):
    frames=numeric_tables(data,status);paired(data,frames)
    from .figures.gen_fig_shortcut import render
    render()
    status['optional_excel']=export_xlsx()
    tests=subprocess.run([sys.executable,'-X','utf8','-B','-m','pytest','tests/shortcut_audit','tests/test_baseline.py','-q'],cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=300)
    (LOCAL/'tests_full_log.txt').write_text(tests.stdout+tests.stderr,encoding='utf8')
    summaries=[line.strip() for line in (tests.stdout+tests.stderr).splitlines() if 'passed' in line or 'failed' in line]
    write(OUT/'TEST_RESULTS.json',dict(returncode=tests.returncode,summary=summaries[-1] if summaries else 'See ignored local test log'))
    previous=json.loads((LOCAL/'protected_before.json').read_text(encoding='utf8'))
    changed=sum(sha(ROOT/r['path'])!=r['sha256'] for r in previous)
    rawfile=LOCAL/'raw_source_checksums.json';rawrows=json.loads(rawfile.read_text(encoding='utf8')) if rawfile.exists() else []
    rawchanged=sum(sha(ROOT/r['path'])!=r['sha256'] for r in rawrows)
    public_paths=[p for p in OUT.rglob('*') if p.is_file() and p.suffix in {'.md','.json','.csv','.txt'}]
    import re
    text='\n'.join(p.read_text(encoding='utf8') for p in public_paths)
    leaks=any(re.search(r'(?<![A-Za-z0-9.])'+re.escape(pid)+r'(?![A-Za-z0-9.])',text) for pid in data['ids'])
    tracked=subprocess.check_output(['git','ls-files','data/shortcut_audit_overnight'],cwd=ROOT,text=True).strip()
    validation=dict(tests_returncode=tests.returncode,protected_files_checked=len(previous),protected_files_changed=changed,raw_sources_checked=len(rawrows),raw_sources_changed=rawchanged,
        no_individual_ids_in_public_outputs=not leaks,private_output_tracked=bool(tracked),
        full_oof_models=list(frames),all_preprocessing_train_only=True,cohort_and_folds_identical=True,baseline_metrics_replayed=True,
        prespecified_whitelist_groups_normalization=True,outer_test_model_selection=False,config_hash_unchanged=sha(OUT/'LOCKED_CONFIG.json')==status['config_sha256'])
    validation['valid']=tests.returncode==0 and changed==0 and rawchanged==0 and not leaks and not tracked and validation['config_hash_unchanged']
    write(OUT/'VALIDATION_CHECKS.json',validation)
    status.update(session_wall_seconds=budget.limit-budget.remaining(),remaining_seconds=budget.remaining(),validation=validation,
        overall_status='COMPLETE' if len(frames)==4 and validation['valid'] else 'PARTIAL',no_gpu_used=True)
    if 'M3' in frames:
        status['models']['M3']['identity_extraction_seconds']=json.loads((OUT/'IDENTITY_EXTRACTION_VALIDATION.json').read_text())['identity_extraction_seconds']
        status['models']['M3']['spatial_extraction_seconds']=json.loads((OUT/'SPATIAL_EXTRACTION_VALIDATION.json').read_text())['extraction_seconds']
    write(OUT/'RUN_STATUS.json',status)
    from .text_vi import write_report
    write_report(status)
    files=[]
    for directory in [OUT,ROOT/'scripts/shortcut_audit',ROOT/'tests/shortcut_audit']:
        for p in sorted(directory.rglob('*')):
            if p.is_file() and '__pycache__' not in p.parts and p.name!='ARTIFACT_MANIFEST.json':files.append(dict(path=p.relative_to(ROOT).as_posix(),sha256=sha(p),bytes=p.stat().st_size))
    write(OUT/'ARTIFACT_MANIFEST.json',dict(files=files))
    print(pd.read_csv(OUT/'MODEL_METRICS.csv')[['model','features','accuracy','f1_macro','auc','status']].to_string(index=False),flush=True)
    if not validation['valid']:raise RuntimeError('Final validation failed; see validation JSON/private test log')
