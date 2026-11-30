"""Meaningful checks for grouping, normalization, Train-only fits and bootstrap."""
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.shortcut_audit.core import normalize_record,bootstrap_f1,inputs,align,baseline_modules,QUALITY,MOTOR


def record():
    n=11
    return dict(x=np.linspace(50,75,n),y=np.linspace(-4,8,n)**2,time=np.arange(n)*.01,
        pressure=np.arange(n)+10,pen_status=np.arange(n)%2,tilt=np.ones(n)*30,azimuth=np.ones(n)*90)


def test_spatial_transform_formula_and_untouched_channels():
    r=record();before={k:v.copy() for k,v in r.items()};n,radius=normalize_record(r)
    expected=np.sqrt(np.mean((r['x']-r['x'][0])**2+(r['y']-r['y'][0])**2))
    assert radius==expected and n['x'][0]==n['y'][0]==0
    assert np.isclose(np.mean(n['x']**2+n['y']**2),1.)
    for k in r:
        assert np.array_equal(r[k],before[k])
        if k not in ['x','y']:assert np.array_equal(n[k],r[k])


def test_spatial_translation_and_positive_scale_consistency():
    r=record();n,_=normalize_record(r);other=dict(r,x=r['x']*5+234,y=r['y']*5-170)
    nn,_=normalize_record(other)
    np.testing.assert_allclose(n['x'],nn['x'],atol=1e-12);np.testing.assert_allclose(n['y'],nn['y'],atol=1e-12)


def test_zero_radius_epsilon_is_finite():
    r=record();r['x']=np.ones(11)*9;r['y']=np.ones(11)*4;n,radius=normalize_record(r)
    assert radius==0 and not n['x'].any() and not n['y'].any()


def test_mapping_and_quality_whitelist_preserve_cohort():
    d=inputs();assert d['M1'].shape==(258,8) and d['M2'].shape==(258,350)
    assert not set(QUALITY)&{'group','id_city','id_school_ppp','participant_id','label'}
    assert set(d['mapping'].iloc[d['motor_columns']].group)==set(MOTOR)
    for fold in range(6):
        tr=set(d['ids'][d['fold']!=fold]);te=set(d['ids'][d['fold']==fold])
        assert not tr&te and len(tr)==215 and len(te)==43


def test_join_rejects_duplicate_or_missing_participants():
    with pytest.raises(ValueError):align(pd.DataFrame({'participant_id':['a','a']}),['a'])
    with pytest.raises(ValueError):align(pd.DataFrame({'participant_id':['a']}),['a','b'])


def test_baseline_preprocessing_cannot_fit_test_extremes():
    e,_=baseline_modules();model=e.classifiers(42)['LightGBM'];pipe=e.build_pipeline('LightGBM',model)
    # Only test the preprocessing components; no synthetic classifier training needed.
    train=np.array([[1.,np.nan],[2.,4.],[3.,6.],[4.,8.]])
    preprocessing=pipe[:-1];preprocessing.fit(train)
    med=preprocessing[0].statistics_.copy();mean=preprocessing[-1].mean_.copy();scale=preprocessing[-1].scale_.copy()
    preprocessing.transform([[1e10,-1e10]])
    np.testing.assert_array_equal(preprocessing[0].statistics_,med)
    np.testing.assert_array_equal(preprocessing[-1].mean_,mean)
    np.testing.assert_array_equal(preprocessing[-1].scale_,scale)
    assert model.get_params()==json.loads((ROOT/'results/cv/settings.json').read_text())['classifiers']['LightGBM']


def test_paired_bootstrap_matches_sklearn_and_uses_matched_indices():
    y=np.array([0,0,0,1,1,1]);a=np.array([0,1,0,1,0,1]);b=np.array([0,0,0,1,1,1])
    ix=np.random.default_rng(42).integers(0,6,(30,6))
    actual=bootstrap_f1(y,a,ix)
    expected=np.array([f1_score(y[r],a[r],labels=[0,1],average='macro',zero_division=0) for r in ix])
    np.testing.assert_allclose(actual,expected,atol=1e-15)
    np.testing.assert_array_equal(bootstrap_f1(y,a,ix)-bootstrap_f1(y,a,ix),0)


def test_spatial_extractor_uses_real_record_api_not_feature_scaling():
    sys.path.insert(0,str(ROOT/'src'))
    from diagramo.branches.kinematic import extract
    r=record();normalized,_=normalize_record(r)
    original,names=extract(r);changed,newnames=extract(normalized)
    assert original.shape==changed.shape==(74,) and names==newnames
    assert not np.array_equal(original,changed)
    pressure=[i for i,k in enumerate(names) if k.startswith('pressure_')]
    np.testing.assert_array_equal(original[pressure],changed[pressure])


def test_entrypoint_help_does_not_read_data_or_fit(monkeypatch,capsys):
    from scripts.shortcut_audit import run
    monkeypatch.setattr(run,'inputs',lambda:pytest.fail('Help unexpectedly accessed cohort'))
    with pytest.raises(SystemExit) as exc:run.main(['--help'])
    assert exc.value.code==0 and '--max-hours' in capsys.readouterr().out
