import numpy as np
import pandas as pd
import pytest

from arabic_t2v.statistics import (
    controlled_ablation_statistics,
    holm_adjust,
    paired_bootstrap_difference,
    paired_sign_flip_test,
    per_query_metric_arrays,
)


def test_holm_adjust_preserves_input_order_and_is_monotone_by_rank():
    values = np.array([0.01, 0.04, 0.03, 0.002])
    adjusted = holm_adjust(values)
    assert adjusted.shape == values.shape
    assert np.all(adjusted >= values)
    assert np.all(adjusted <= 1)
    assert adjusted[3] == pytest.approx(0.008)


def test_paired_bootstrap_and_sign_flip_are_reproducible():
    values = np.array([1.0, 0.0, -1.0, 1.0])
    first = paired_bootstrap_difference(values, n_resamples=500, seed=5)
    second = paired_bootstrap_difference(values, n_resamples=500, seed=5)
    assert first == second
    p1 = paired_sign_flip_test(values, n_permutations=500, seed=5)
    p2 = paired_sign_flip_test(values, n_permutations=500, seed=5)
    assert p1 == p2
    assert 0 < p1 <= 1


def test_controlled_ablation_statistics_reports_four_metrics():
    control = np.array([1, 2, 6, 15, 30, 100])
    treatment = np.array([2, 3, 7, 16, 40, 200])
    ci, tests = controlled_ablation_statistics(
        control,
        treatment,
        n_bootstrap=300,
        n_permutations=500,
        seed=11,
    )
    assert ci["metric"].tolist() == ["Recall@1", "Recall@5", "Recall@10", "MRR"]
    assert len(tests) == 4
    assert (tests["permutations"] == 500).all()


def test_paired_metric_arrays_reject_mismatched_query_order():
    ranks = pd.DataFrame(
        {
            "language": ["en", "en", "msa", "msa"],
            "row_index": [0, 1, 0, 1],
            "video_id": ["v1", "v2", "v2", "v1"],
            "worst_rank": [1, 2, 1, 3],
        }
    )
    with pytest.raises(ValueError, match="Query order differs"):
        per_query_metric_arrays(ranks, ("en", "msa"))
