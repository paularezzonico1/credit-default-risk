"""Correctness and determinism tests for the bootstrap / drift inference tools."""

import numpy as np

from creditrisk.inference import (
    bootstrap_auc,
    bootstrap_auc_difference,
    bootstrap_ci,
    population_stability_index,
)


def test_bootstrap_ci_brackets_point_and_is_reproducible():
    rng = np.random.default_rng(0)
    values = rng.normal(100, 10, size=1000)
    a = bootstrap_ci(values, np.random.default_rng(1))
    b = bootstrap_ci(values, np.random.default_rng(1))
    assert a.lo <= a.point <= a.hi
    assert (a.lo, a.hi) == (b.lo, b.hi)  # same seed -> identical CI


def test_bootstrap_ci_narrows_with_more_data():
    rng = np.random.default_rng(2)
    small = bootstrap_ci(rng.normal(0, 1, 100), np.random.default_rng(3))
    large = bootstrap_ci(rng.normal(0, 1, 10000), np.random.default_rng(3))
    assert (large.hi - large.lo) < (small.hi - small.lo)


def test_bootstrap_auc_point_matches_and_brackets():
    rng = np.random.default_rng(4)
    y = rng.integers(0, 2, size=800)
    score = y * 0.5 + rng.random(800) * 0.5  # informative but noisy
    ci = bootstrap_auc(y, score, np.random.default_rng(5))
    assert ci.lo <= ci.point <= ci.hi
    assert 0.0 <= ci.lo and ci.hi <= 1.0


def test_auc_difference_zero_for_identical_scores():
    rng = np.random.default_rng(6)
    y = rng.integers(0, 2, size=500)
    score = rng.random(500)
    d = bootstrap_auc_difference(y, score, score, np.random.default_rng(7))
    assert abs(d.diff) < 1e-12
    assert d.prob_a_better == 0.0
    assert abs(d.hi - d.lo) < 1e-9


def test_auc_difference_detects_a_clearly_better_model():
    rng = np.random.default_rng(8)
    y = rng.integers(0, 2, size=1500)
    good = y + rng.normal(0, 0.1, size=1500)   # near-perfect ranker
    bad = rng.random(1500)                       # noise
    d = bootstrap_auc_difference(y, good, bad, np.random.default_rng(9))
    assert d.diff > 0
    assert d.prob_a_better > 0.9
    assert d.lo > 0  # CI excludes zero


def test_psi_zero_for_identical_and_positive_for_shift():
    rng = np.random.default_rng(10)
    base = rng.normal(0, 1, 5000)
    same = rng.normal(0, 1, 5000)
    shifted = rng.normal(2, 1, 5000)
    assert population_stability_index(base, base) < 1e-9
    assert population_stability_index(base, same) < 0.05  # sampling noise only
    big = population_stability_index(base, shifted)
    assert big > 0.25  # a 2-sigma shift is a major PSI
    assert big >= 0.0
