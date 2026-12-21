"""Tie-aware ranking metrics for one-query/one-ground-truth video retrieval."""

from __future__ import annotations

import numpy as np
import pandas as pd


def rank_similarity_matrix(similarity: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return best rank, conservative worst rank, and diagonal positive scores.

    The diagonal is the ground-truth pairing, so query and candidate rows must
    already be aligned by ``video_id``. Exact floating-point equality defines a
    tie, matching the ranking policy used in the recorded experiments.
    """
    matrix = np.asarray(similarity)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"Expected a square similarity matrix, got {matrix.shape}")
    if matrix.shape[0] == 0:
        raise ValueError("Similarity matrix must not be empty")
    if not np.isfinite(matrix).all():
        raise ValueError("Similarity matrix contains NaN or Inf")

    positives = matrix[np.arange(len(matrix)), np.arange(len(matrix))]
    greater = (matrix > positives[:, None]).sum(axis=1)
    equal = (matrix == positives[:, None]).sum(axis=1)
    best = greater + 1
    worst = greater + equal
    return best.astype(np.int32), worst.astype(np.int32), positives.astype(np.float32)


def summarize_ranks(
    language: str,
    best: np.ndarray,
    worst: np.ndarray,
    scores: np.ndarray,
) -> dict[str, float | int | str]:
    best = np.asarray(best, dtype=np.int32)
    worst = np.asarray(worst, dtype=np.int32)
    scores = np.asarray(scores, dtype=np.float32)
    if not (len(best) == len(worst) == len(scores)) or len(worst) == 0:
        raise ValueError("Rank and score vectors must have equal, nonzero length")
    if np.any(best < 1) or np.any(worst < best):
        raise ValueError("Ranks must satisfy 1 <= best_rank <= worst_rank")
    if not np.isfinite(scores).all():
        raise ValueError("Positive-pair similarity scores contain NaN or Inf")

    return {
        "language": language,
        "queries": int(len(worst)),
        "candidate_videos": int(len(worst)),
        "Recall@1_best_%": float(np.mean(best <= 1) * 100),
        "Recall@5_best_%": float(np.mean(best <= 5) * 100),
        "Recall@10_best_%": float(np.mean(best <= 10) * 100),
        "Recall@1_worst_%": float(np.mean(worst <= 1) * 100),
        "Recall@5_worst_%": float(np.mean(worst <= 5) * 100),
        "Recall@10_worst_%": float(np.mean(worst <= 10) * 100),
        "Median_Rank_best": float(np.median(best)),
        "Median_Rank_worst": float(np.median(worst)),
        "Mean_Rank_best": float(np.mean(best)),
        "Mean_Rank_worst": float(np.mean(worst)),
        "MRR_best": float(np.mean(1.0 / best)),
        "MRR_worst": float(np.mean(1.0 / worst)),
        "Queries_with_exact_ties": int(np.sum(best < worst)),
        "Total_extra_tied_candidates": int(np.sum(worst - best)),
        "Mean_correct_similarity": float(np.mean(scores)),
        "Median_correct_similarity": float(np.median(scores)),
    }


def query_rank_frame(
    language: str,
    video_ids: list[str],
    best: np.ndarray,
    worst: np.ndarray,
    scores: np.ndarray,
) -> pd.DataFrame:
    if len(video_ids) != len(best):
        raise ValueError("video_ids and ranks have different lengths")
    return pd.DataFrame(
        {
            "language": language,
            "row_index": np.arange(len(video_ids), dtype=np.int32),
            "video_id": video_ids,
            "correct_video_similarity": scores,
            "best_rank": best,
            "worst_rank": worst,
            "exact_tie_count": worst - best + 1,
        }
    )


def summarize_single_condition(best: np.ndarray, worst: np.ndarray) -> dict[str, float | int]:
    """Compact summary used by the controlled prefix ablation."""
    best = np.asarray(best, dtype=np.int32)
    worst = np.asarray(worst, dtype=np.int32)
    if len(best) == 0 or len(best) != len(worst):
        raise ValueError("Best and worst rank arrays must have equal, nonzero length")
    if np.any(best < 1) or np.any(worst < best):
        raise ValueError("Ranks must satisfy 1 <= best_rank <= worst_rank")
    return {
        "queries": int(len(worst)),
        "Recall@1": float(np.mean(worst <= 1)),
        "Recall@5": float(np.mean(worst <= 5)),
        "Recall@10": float(np.mean(worst <= 10)),
        "MRR": float(np.mean(1.0 / worst)),
        "median_worst_rank": float(np.median(worst)),
        "mean_worst_rank": float(np.mean(worst)),
        "exact_tie_queries": int(np.sum(best < worst)),
    }
