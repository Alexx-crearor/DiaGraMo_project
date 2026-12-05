"""Regression tests for the numerical and fold-matching contracts."""
import unittest

import numpy as np
from sklearn.metrics import roc_auc_score

from cache import make_arrays
from diagnostics import record_at, synthetic
from evaluation import boot_auc
from signals import CADENCE, transform


class SignalTests(unittest.TestCase):
    def test_timestamps_keep_a_distinct_event_at_duplicate_time(self):
        record = synthetic()
        raw, processed = transform(record, 'T1')
        np.testing.assert_array_equal(raw['time'], record['time'])
        self.assertNotEqual(raw['x'][15], raw['x'][16])
        self.assertTrue(processed['boundary'][16])
        self.assertFalse(processed['velocity_valid'][16])
        self.assertFalse(processed['acceleration_valid'][17])
        self.assertTrue(processed['boundary'][np.argmax(processed['dt'])])

    def test_midpoint_acceleration_for_irregular_quadratic(self):
        t = np.array([0, .004, .012, .017, .028])
        record = dict(record_at(t, np.ones_like(t), 1.), x=3*t*t, y=-t*t)
        _, pre = transform(record, 'T1')
        np.testing.assert_allclose(pre['physical'][2:, 11], 6.)
        np.testing.assert_allclose(pre['physical'][2:, 12], -2.)

    def test_resample_keeps_air_and_break_endpoints(self):
        record = synthetic()
        raw, pre = transform(record, 'T2')
        for key in record:
            np.testing.assert_array_equal(raw[key][raw['pen_status']==0], record[key][record['pen_status']==0])
        np.testing.assert_equal(raw['time'][[0, -1]], record['time'][[0, -1]])
        self.assertFalse(np.any((raw['time'] > .255) & (raw['time'] < .31)))
        self.assertEqual(np.count_nonzero(np.diff(raw['time']) == 0), 1)
        self.assertTrue(pre['boundary'][np.flatnonzero(raw['time'] == .31)[0]])
        self.assertEqual(np.count_nonzero(np.diff(raw['pen_status'])), 2)

    def test_resample_near_grid_preserves_precision(self):
        t = 10. + .005 * np.arange(100)
        t[1] = np.nextafter(t[1], t[2])
        record = record_at(t, np.ones_like(t), 5.)
        output, _ = transform(record, 'T2')
        np.testing.assert_array_equal(output['time'], t)
        t = np.array([0., .002, .00501])
        output, pre = transform(record_at(t, np.ones_like(t), 5.), 'T2')
        np.testing.assert_array_equal(output['time'], t[[0, -1]])
        self.assertEqual(pre['boundary'].sum(), 1)

    def test_smoothing_does_not_cross_boundaries(self):
        record = synthetic()
        reference, t1 = transform(record, 'T1')
        smooth, t3 = transform(record, 'T3')
        keep = t1['boundary'] | np.r_[t1['boundary'][1:], True] | (t1['pen'] == 0)
        np.testing.assert_array_equal(reference['x'][keep], smooth['x'][keep])
        np.testing.assert_array_equal(t1['boundary'], t3['boundary'])
        self.assertTrue(np.any(reference['x'] != smooth['x']))

    def test_clock_ablation_uses_pen_cuts_and_ordinal_motion(self):
        record = synthetic()
        at, a = transform(record, 'T4_clock')
        bt, b = transform(dict(record, time=record['time']*1000), 'T4_clock')
        np.testing.assert_array_equal(at['time'], bt['time'])
        np.testing.assert_array_equal(a['values'], b['values'])
        np.testing.assert_array_equal(a['boundary'], np.r_[True, np.diff(record['pen_status']) != 0])
        self.assertTrue((a['values'][:, 5:7] == 0).all())

    def test_scale_changes_signal_and_metadata_consistently(self):
        t = np.arange(50) * CADENCE
        record = record_at(t, np.ones_like(t), 5.)
        modified = dict(record, x=record['x']*30 + 8, y=record['y']*30-3, pressure=record['pressure']*50)
        a, meta_a, _ = make_arrays(['task'], {'task': ('key', record)}, 'T4_scale')
        b, meta_b, _ = make_arrays(['task'], {'task': ('key', modified)}, 'T4_scale')
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(meta_a['segment_relation'], meta_b['segment_relation'])

    def test_normalizer_moments_precede_float16_packing(self):
        record = synthetic()
        _, pre = transform(record, 'T1')
        x, arrays, _ = make_arrays(['task'], {'task': ('key', record)}, 'T1')
        full = pre['values'].astype('float64')
        np.testing.assert_allclose(arrays['statistics'], np.stack([full.mean(0), np.square(full).mean(0)]))
        packed = x[np.arange(x.shape[1])[None, :] < arrays['length'][:, None]].astype('float64')
        self.assertGreater(np.max(np.abs(arrays['statistics'][0] - packed.mean(0))), 1e-8)


class EvaluationTests(unittest.TestCase):
    def test_auc_accounts_for_replacement_and_ties(self):
        y = np.array([0, 0, 1, 1, 0, 1])
        p = np.array([.1, .4, .4, .7, .1, .3])
        index = np.array([[0, 4, 1, 2, 3, 5], [1, 2, 2, 1, 5, 5], [0, 2, 3, 5, 0, 0]])
        expected = [roc_auc_score(y[i], p[i]) for i in index]
        np.testing.assert_allclose(boot_auc(y, p, index), expected)


if __name__ == '__main__':
    unittest.main()
