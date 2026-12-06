import numpy as np

import robustness
from motor import CHANGED, motor_channels
from permutation import blocks, shuffled
from robustness import motion_error, perturb
from temporal_preprocessing_source_audit.signals import transform


def record(t,x,y):
    return dict(time=t,x=x,y=y,pen_status=np.ones(len(t)),pressure=np.linspace(0,6000,len(t)),
                azimuth=np.zeros(len(t)),tilt=np.ones(len(t))*40)


def test_permutation_preserves_source_fold_and_original_labels():
    source=np.repeat(['a','b'],12)
    fold=np.tile(np.repeat(np.arange(6),2),2)
    y=np.tile([0,1],12)
    partition=blocks(source,fold)
    a=shuffled(y,partition,0,10)
    b=shuffled(y,partition,0,10)
    np.testing.assert_array_equal(a,b)
    np.testing.assert_array_equal(y,np.tile([0,1],12))
    assert all(y[cell].sum()==a[cell].sum() for cell in partition)


def test_motor_curvature_circle_and_preserved_raw_channels():
    t=np.arange(81)*.005
    raw,pre=transform(record(t,np.cos(t),np.sin(t)),'T2')
    x,diagnostics=motor_channels(raw,pre)
    keep=[i for i in range(21) if i not in CHANGED]
    np.testing.assert_array_equal(x[:,keep],pre['values'][:,keep])
    np.testing.assert_allclose(np.expm1(x[2:,12]),1.,rtol=1e-6)
    assert diagnostics['spikes']==0


def test_motor_masks_first_derivatives_after_pen_transition():
    t=np.arange(24)*.005
    rec=record(t,t,np.zeros_like(t))
    rec['pen_status'][7:11]=0
    raw,pre=transform(rec,'T2')
    x,_=motor_channels(raw,pre)
    assert np.all(x[~pre['velocity_valid'],8:10]==0)
    assert np.all(x[~pre['acceleration_valid'],11:13]==0)
    assert np.all(x[:,12]==0)


def test_raw_perturbations_preserve_pen_and_are_affine():
    t=np.arange(12)*.005+2
    source=record(t,t*3,t*2)
    for scenario in ['translation','scale','clock','pressure']:
        edited=perturb(source,scenario)
        np.testing.assert_array_equal(edited['pen_status'],source['pen_status'])
        assert len(edited['time'])==len(t)
    np.testing.assert_allclose(np.diff(perturb(source,'clock')['time']),np.diff(t)*1.005)
    np.testing.assert_allclose(np.diff(perturb(source,'scale')['x']),np.diff(source['x'])*.98)
    np.testing.assert_allclose(perturb(source,'pressure')['pressure'],source['pressure']*.98)


def test_motion_error_reports_missing_ratio_without_nan():
    columns=['samples','segments','pen_transitions','duration','contact_path','velocity_rms','acceleration_rms','jerk_rms','pressure_rms']
    stat=dict.fromkeys(columns,0)
    assert motion_error([stat],[stat])['duration_ratio'] is None


def test_acquisition_prefetch_uses_each_participants_pending_models(monkeypatch):
    assignments = {'first': ['T0', 'T2'], 'second': ['motor_raw']}
    monkeypatch.setattr(robustness, 'pack_records', lambda pid, tasks, models: (pid, tasks, models))
    assert list(robustness.items(assignments, ['drawing'])) == [
        (pid, (pid, ['drawing'], models)) for pid, models in assignments.items()
    ]
