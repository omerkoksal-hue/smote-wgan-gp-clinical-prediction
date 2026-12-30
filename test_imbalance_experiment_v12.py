import numpy as np
import pandas as pd
import imbalance_experiment_v12 as E
import threshold_imbalance_analysis_v12 as A

Y = pd.Series([0] * 500 + [1] * 268)


def test_counts_and_all_negatives_kept():
    for ratio, n in ((5, 100), (10, 50)):
        r = E.thin_positives(Y, ratio, 0, 42)
        assert Y.iloc[r].sum() == n and (Y.iloc[r] == 0).sum() == 500 and len(set(r)) == len(r)


def test_nested_reproducible_and_new_per_repeat():
    a, b = set(E.thin_positives(Y, 5, 3, 42)), set(E.thin_positives(Y, 10, 3, 42))
    assert b < a
    assert set(E.thin_positives(Y, 5, 3, 42)) == a and set(E.thin_positives(Y, 5, 4, 42)) != a


def test_threshold_rules_are_applied():
    p = pd.DataFrame(dict(fold=1, model='LR', augmentation='none', y_true=[1, 1, 0, 0], prob=[.4, .6, .2, .3], threshold=.35))
    T = A.fold_metrics(p)
    assert np.isclose(T[('f1_default', 'LR', 'none')].iloc[0], 2 / 3) and T[('f1_tuned', 'LR', 'none')].iloc[0] == 1


def test_minimum_number_of_positives():
    heart = pd.Series([0] * 160 + [1] * 137)
    assert heart.iloc[E.thin_positives(heart, 5, 0, 42)].sum() == 32
    try:
        E.thin_positives(heart, 10, 0, 42)
    except ValueError:
        return
    raise AssertionError('10:1 on the heart data must be refused')


def test_plan():
    assert E.parse_plan(['heart:5', 'breast_cancer:10']) == [('heart', 5.0), ('breast_cancer', 10.0)]
