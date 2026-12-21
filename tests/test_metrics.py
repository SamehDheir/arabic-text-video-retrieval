import numpy as np

from arabic_t2v.metrics import rank_similarity_matrix, summarize_ranks


def test_rank_similarity_with_exact_ties_uses_best_and_worst_bounds():
    matrix = np.array([
        [0.9, 0.9, 0.1],
        [0.2, 0.8, 0.1],
        [0.1, 0.2, 0.7],
    ], dtype=np.float32)
    best, worst, positives = rank_similarity_matrix(matrix)
    assert best.tolist() == [1, 1, 1]
    assert worst.tolist() == [2, 1, 1]
    assert np.allclose(positives, [0.9, 0.8, 0.7])


def test_metrics_use_conservative_worst_rank():
    best = np.array([1, 2, 5, 10])
    worst = np.array([2, 2, 6, 10])
    scores = np.array([0.8, 0.7, 0.5, 0.4])
    row = summarize_ranks("test", best, worst, scores)
    assert row["Recall@1_worst_%"] == 0.0
    assert row["Recall@5_worst_%"] == 50.0
    assert row["Recall@10_worst_%"] == 100.0
    assert row["Queries_with_exact_ties"] == 2
    assert np.isclose(row["MRR_worst"], np.mean(1 / worst))


def test_rank_similarity_rejects_non_square_matrix():
    try:
        rank_similarity_matrix(np.zeros((2, 3)))
    except ValueError as exc:
        assert "square" in str(exc)
    else:
        raise AssertionError("Expected ValueError")
