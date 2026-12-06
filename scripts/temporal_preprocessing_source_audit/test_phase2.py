"""Protect participant alignment, interval boundaries and paired decision accounting."""
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import balanced_accuracy_score, f1_score

from diagnostics import synthetic
from phase2_group import changes, summarize
from phase2_motion import FIELDS, audit_record, histogram
from phase2_probe import alignment_bank, hard_scores
from phase2_report import embedding_deltas


def test_permutation_stays_within_fold_and_group():
    folds = np.repeat(np.arange(6), 10)
    group = np.tile(np.repeat([0,1],5),6)
    eligible = np.ones(len(folds),dtype=bool)
    eligible[::10] = False
    bank = alignment_bank(folds,group,eligible)
    for order in bank:
        np.testing.assert_array_equal(folds[order], folds)
        np.testing.assert_array_equal(group[order], group)
        np.testing.assert_array_equal(order[~eligible],np.flatnonzero(~eligible))
        np.testing.assert_array_equal(np.sort(order), np.arange(len(folds)))
    assert np.any(bank[1:] != bank[0])


def test_scores_match_reference_on_supported_classes():
    y = np.array(['a','b','c','b','a'])
    pred = np.array(['a','c','c','a','a'])
    scores = hard_scores(y,pred)
    np.testing.assert_allclose(scores['f1_macro'],f1_score(y,pred,average='macro'))
    np.testing.assert_allclose(scores['balanced_accuracy'],balanced_accuracy_score(y,pred))


def test_stroke_alignment_keeps_boundaries_and_zero_dt_outside_positive_bin():
    stroke, whole, contact, rec = audit_record(synthetic())
    np.testing.assert_array_equal(stroke[:,1,FIELDS.index('duration')],stroke[:,2,FIELDS.index('duration')])
    assert np.sum(stroke[:,1,0] != stroke[:,2,0]) > 0
    assert all(c[1:] == rec[0][1:] for c in rec)
    assert whole[0,0] == 1 and contact[0,0] == 0
    np.testing.assert_array_equal(histogram(np.array([-.1,0.,.001,.005,.006,.02,.04])),[2,1,1,1,1,1])


def test_decision_changes_count_wrong_and_correct_on_same_people():
    part = changes(pd.DataFrame(dict(label=[0,1,0,1,0,1], probability=[.5,.2,.7,.9,.1,.9],
                                     t0_probability=[.8,.6,.5,.9,.9,.2])))
    assert part.outcome.tolist() == ['corrected','regressed','regressed','unchanged_correct','corrected','corrected']
    row = summarize(part)
    assert (row['corrected'], row['regressed'], row['label_switches']) == (3,2,5)


def test_embedding_deltas_match_only_same_probe_scope_and_support():
    scope = dict(fold='pooled', target='id_school_ppp', group='0', method='logistic', status='complete',
                 n=109, classes=8, unseen_test=0, accuracy=.31, balanced_accuracy=.24)
    probe = pd.DataFrame([dict(scope, representation='T0', f1_macro=.23),
                          dict(scope, representation='T1', f1_macro=.27),
                          dict(scope, representation='T2', f1_macro=.1, status='pending')])
    match = embedding_deltas(probe)
    assert match.representation.tolist() == ['T1']
    assert match.n.tolist() == [109]
    np.testing.assert_allclose(match.delta_f1_macro, [.04])
    probe.loc[1, 'n'] = 108
    with pytest.raises(ValueError, match='identical support'):
        embedding_deltas(probe)
