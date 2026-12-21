"""End-to-end evaluation from saved text/video embeddings or similarity matrices."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from . import LANGUAGES, MODEL_ID
from .io_utils import read_csv, write_csv_atomic, write_json_atomic
from .metrics import query_rank_frame, rank_similarity_matrix, summarize_ranks, summarize_single_condition
from .statistics import analyze_language_pairs, controlled_ablation_statistics


def _validate_embeddings(array: np.ndarray, label: str, expected_rows: int | None = None) -> np.ndarray:
    value = np.asarray(array, dtype=np.float32)
    if value.ndim != 2:
        raise ValueError(f"{label} must be 2D; got {value.shape}")
    if expected_rows is not None and value.shape[0] != expected_rows:
        raise ValueError(f"{label} has {value.shape[0]} rows; expected {expected_rows}")
    if not np.isfinite(value).all():
        raise ValueError(f"{label} contains NaN or Inf")
    norms = np.linalg.norm(value, axis=1)
    if not np.allclose(norms, 1.0, atol=1e-3):
        raise ValueError(f"{label} is not L2-normalized (norm range {norms.min():.6f}..{norms.max():.6f})")
    return value


def evaluate_embeddings(
    *,
    text_embedding_dir: str | Path,
    video_embeddings_file: str | Path,
    paragraph_csv: str | Path,
    text_index_csv: str | Path,
    video_index_csv: str | Path,
    output_dir: str | Path,
    languages: Iterable[str] = LANGUAGES,
    n_bootstrap: int = 10_000,
    n_permutations: int = 10_000,
    seed: int = 42,
) -> dict[str, Path]:
    """Compute full similarity matrices, tie-aware rankings, metrics, and tests."""
    text_dir = Path(text_embedding_dir)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    langs = tuple(languages)
    if not langs:
        raise ValueError("At least one language is required")

    paragraphs = read_csv(paragraph_csv)
    text_index = read_csv(text_index_csv)
    video_index = read_csv(video_index_csv)
    if "video_id" not in paragraphs or "video_id" not in text_index or "video_id" not in video_index:
        raise ValueError("Paragraph and index files must contain video_id")
    paragraph_ids = paragraphs["video_id"].astype(str).tolist()
    text_ids = text_index["video_id"].astype(str).tolist()
    video_ids = video_index["video_id"].astype(str).tolist()
    if len(set(paragraph_ids)) != len(paragraph_ids):
        raise ValueError("Paragraph video_id values are not unique")
    if paragraph_ids != text_ids:
        raise ValueError("Paragraph and text index order differ")
    if paragraph_ids != video_ids:
        raise ValueError("Paragraph and video index order differ")

    videos = _validate_embeddings(np.load(video_embeddings_file, mmap_mode="r"), "video embeddings", len(video_ids))
    similarity_matrices: dict[str, np.ndarray] = {}
    metric_rows: list[dict[str, object]] = []
    rank_frames: list[pd.DataFrame] = []

    for language in langs:
        embedding_file = text_dir / f"text_embeddings_{language}.npy"
        if not embedding_file.is_file():
            raise FileNotFoundError(f"Missing text embeddings for {language}: {embedding_file}")
        texts = _validate_embeddings(np.load(embedding_file, mmap_mode="r"), f"{language} text embeddings", len(video_ids))
        if texts.shape[1] != videos.shape[1]:
            raise ValueError(f"Embedding dimension mismatch for {language}: {texts.shape[1]} vs {videos.shape[1]}")
        similarities = np.asarray(texts @ videos.T, dtype=np.float32)
        best, worst, positive = rank_similarity_matrix(similarities)
        metric_rows.append(summarize_ranks(language, best, worst, positive))
        rank_frames.append(query_rank_frame(language, video_ids, best, worst, positive))
        similarity_matrices[f"similarity_{language}"] = similarities

    metrics_df = pd.DataFrame(metric_rows)
    ranks_df = pd.concat(rank_frames, ignore_index=True)
    write_csv_atomic(out / "retrieval_metrics.csv", metrics_df)
    write_csv_atomic(out / "per_query_retrieval_ranks.csv", ranks_df)

    similarity_tmp = out / "similarity_matrices.tmp.npz"
    np.savez_compressed(similarity_tmp, **similarity_matrices)
    similarity_path = out / "similarity_matrices.npz"
    similarity_tmp.replace(similarity_path)

    pairwise_df, bootstrap_df = analyze_language_pairs(
        ranks_df,
        langs,
        n_bootstrap=n_bootstrap,
        n_permutations=n_permutations,
        seed=seed,
    )
    write_csv_atomic(out / "paired_permutation_holm_tests.csv", pairwise_df)
    write_csv_atomic(out / "bootstrap_confidence_intervals.csv", bootstrap_df)

    metadata = {
        "model_id": MODEL_ID,
        "experiment": "Text-to-Video Retrieval",
        "num_queries_per_language": len(video_ids),
        "num_candidate_videos": len(video_ids),
        "embedding_dimensions": int(videos.shape[1]),
        "languages": list(langs),
        "similarity_metric": "Cosine Similarity",
        "similarity_computation": "dot product between L2-normalized embeddings",
        "retrieval_direction": "Text-to-Video",
        "ground_truth": "matching video_id (diagonal after validated ID alignment)",
        "recall_cutoffs": [1, 5, 10],
        "tie_policy": "best and worst rank bounds under exact similarity ties; inferential metrics use worst rank",
        "bootstrap_resamples": n_bootstrap,
        "permutation_samples_per_pair_metric": n_permutations,
        "multiple_testing_correction": "Holm-Bonferroni over 24 language-pair/metric tests",
        "random_seed": seed,
        "model_revision": "not recoverable from historical embedding metadata; use pinned revision for fresh extraction",
    }
    write_json_atomic(out / "retrieval_metadata.json", metadata)
    return {
        "metrics": out / "retrieval_metrics.csv",
        "per_query": out / "per_query_retrieval_ranks.csv",
        "similarities": similarity_path,
        "pairwise_tests": out / "paired_permutation_holm_tests.csv",
        "bootstrap_ci": out / "bootstrap_confidence_intervals.csv",
        "metadata": out / "retrieval_metadata.json",
    }


def evaluate_similarity_archive(
    similarity_archive: str | Path,
    video_index_csv: str | Path,
    output_dir: str | Path,
    *,
    languages: Iterable[str] = LANGUAGES,
    prefix_mode: bool = False,
    n_bootstrap: int = 10_000,
    n_permutations: int = 50_000,
    seed: int = 42,
) -> dict[str, Path]:
    """Re-evaluate archived similarity matrices without needing model weights."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    index = read_csv(video_index_csv)
    video_ids = index["video_id"].astype(str).tolist()
    with np.load(similarity_archive, allow_pickle=False) as archive:
        if prefix_mode:
            key_control = "control_similarities"
            key_treatment = "treatment_similarities"
            if key_control not in archive or key_treatment not in archive:
                raise KeyError(f"Archive must contain {key_control} and {key_treatment}")
            control_matrix = np.asarray(archive[key_control], dtype=np.float32)
            treatment_matrix = np.asarray(archive[key_treatment], dtype=np.float32)
        else:
            matrices = {language: np.asarray(archive[f"similarity_{language}"], dtype=np.float32) for language in languages}

    if prefix_mode:
        if control_matrix.shape != (len(video_ids), len(video_ids)) or treatment_matrix.shape != control_matrix.shape:
            raise ValueError("Controlled similarity matrix shape does not match the video index")
        c_best, c_worst, _ = rank_similarity_matrix(control_matrix)
        t_best, t_worst, _ = rank_similarity_matrix(treatment_matrix)
        control_summary = summarize_single_condition(c_best, c_worst)
        treatment_summary = summarize_single_condition(t_best, t_worst)
        summary = pd.DataFrame([
            {"condition": "Control", **control_summary},
            {"condition": "Treatment", **treatment_summary},
        ])
        write_csv_atomic(out / "controlled_retrieval_metrics.csv", summary)
        per_query = pd.DataFrame({
            "video_id": video_ids,
            "control_best_rank": c_best,
            "control_worst_rank": c_worst,
            "treatment_best_rank": t_best,
            "treatment_worst_rank": t_worst,
            "rank_change_treatment_minus_control": t_worst - c_worst,
        })
        for k in (1, 5, 10):
            per_query[f"control_R@{k}"] = (c_worst <= k).astype(int)
            per_query[f"treatment_R@{k}"] = (t_worst <= k).astype(int)
        write_csv_atomic(out / "controlled_per_query_results.csv", per_query)
        transitions = []
        for k in (1, 5, 10):
            c_ok, t_ok = c_worst <= k, t_worst <= k
            transitions.append({
                "metric": f"Recall@{k}",
                "both_success": int((c_ok & t_ok).sum()),
                "control_only": int((c_ok & ~t_ok).sum()),
                "treatment_only": int((~c_ok & t_ok).sum()),
                "neither_success": int((~c_ok & ~t_ok).sum()),
            })
        write_csv_atomic(out / "controlled_success_transitions.csv", pd.DataFrame(transitions))
        ci, tests = controlled_ablation_statistics(
            c_worst, t_worst,
            n_bootstrap=n_bootstrap,
            n_permutations=n_permutations,
            seed=seed,
        )
        write_csv_atomic(out / "paired_bootstrap_confidence_intervals.csv", ci)
        write_csv_atomic(out / "paired_permutation_holm_tests.csv", tests)
        return {
            "metrics": out / "controlled_retrieval_metrics.csv",
            "per_query": out / "controlled_per_query_results.csv",
            "transitions": out / "controlled_success_transitions.csv",
            "bootstrap_ci": out / "paired_bootstrap_confidence_intervals.csv",
            "permutation_tests": out / "paired_permutation_holm_tests.csv",
        }

    all_metrics = []
    all_ranks = []
    for language, matrix in matrices.items():
        if matrix.shape != (len(video_ids), len(video_ids)):
            raise ValueError(f"{language} matrix shape {matrix.shape} does not match ID count {len(video_ids)}")
        best, worst, scores = rank_similarity_matrix(matrix)
        all_metrics.append(summarize_ranks(language, best, worst, scores))
        all_ranks.append(query_rank_frame(language, video_ids, best, worst, scores))
    metrics_df = pd.DataFrame(all_metrics)
    ranks_df = pd.concat(all_ranks, ignore_index=True)
    write_csv_atomic(out / "retrieval_metrics.csv", metrics_df)
    write_csv_atomic(out / "per_query_retrieval_ranks.csv", ranks_df)
    tests, ci = analyze_language_pairs(
        ranks_df, tuple(matrices), n_bootstrap=n_bootstrap,
        n_permutations=n_permutations, seed=seed,
    )
    write_csv_atomic(out / "paired_permutation_holm_tests.csv", tests)
    write_csv_atomic(out / "bootstrap_confidence_intervals.csv", ci)
    return {
        "metrics": out / "retrieval_metrics.csv",
        "per_query": out / "per_query_retrieval_ranks.csv",
        "pairwise_tests": out / "paired_permutation_holm_tests.csv",
        "bootstrap_ci": out / "bootstrap_confidence_intervals.csv",
    }


def evaluate_controlled_ablation_embeddings(
    *,
    control_embeddings_file: str | Path,
    treatment_embeddings_file: str | Path,
    video_embeddings_file: str | Path,
    query_index_csv: str | Path,
    video_index_csv: str | Path,
    output_dir: str | Path,
    n_bootstrap: int = 10_000,
    n_permutations: int = 50_000,
    seed: int = 42,
) -> dict[str, Path]:
    """Evaluate paired Control/Treatment text vectors against one fixed video gallery."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    query_index = read_csv(query_index_csv)
    video_index = read_csv(video_index_csv)
    if "video_id" not in query_index or "video_id" not in video_index:
        raise ValueError("Query and video index files must contain video_id")
    query_ids = query_index["video_id"].astype(str).tolist()
    video_ids = video_index["video_id"].astype(str).tolist()
    if not query_ids or len(query_ids) != len(set(query_ids)):
        raise ValueError("Query video_id values must be nonempty and unique")
    if not video_ids or len(video_ids) != len(set(video_ids)):
        raise ValueError("Video video_id values must be nonempty and unique")
    if query_ids != video_ids:
        raise ValueError("Query and video index ID order differs; paired diagonal ground truth is unsafe")

    control = _validate_embeddings(
        np.load(control_embeddings_file, mmap_mode="r"),
        "Control text embeddings",
        len(query_ids),
    )
    treatment = _validate_embeddings(
        np.load(treatment_embeddings_file, mmap_mode="r"),
        "Treatment text embeddings",
        len(query_ids),
    )
    videos = _validate_embeddings(
        np.load(video_embeddings_file, mmap_mode="r"),
        "Video embeddings",
        len(video_ids),
    )
    if control.shape[1] != treatment.shape[1] or control.shape[1] != videos.shape[1]:
        raise ValueError("Control, Treatment, and video embedding dimensions must match")

    control_similarity = np.asarray(control @ videos.T, dtype=np.float32)
    treatment_similarity = np.asarray(treatment @ videos.T, dtype=np.float32)
    c_best, c_worst, c_scores = rank_similarity_matrix(control_similarity)
    t_best, t_worst, t_scores = rank_similarity_matrix(treatment_similarity)

    metrics = pd.DataFrame([
        {"condition": "Control", **summarize_ranks("Control", c_best, c_worst, c_scores)},
        {"condition": "Treatment", **summarize_ranks("Treatment", t_best, t_worst, t_scores)},
    ])
    # Keep the compact columns used by the historical ablation result table.
    metrics = metrics[[
        "condition", "queries", "Recall@1_worst_%", "Recall@5_worst_%",
        "Recall@10_worst_%", "MRR_worst", "Median_Rank_worst",
        "Mean_Rank_worst", "Queries_with_exact_ties",
    ]].rename(columns={
        "Recall@1_worst_%": "Recall@1",
        "Recall@5_worst_%": "Recall@5",
        "Recall@10_worst_%": "Recall@10",
        "MRR_worst": "MRR",
        "Median_Rank_worst": "median_worst_rank",
        "Mean_Rank_worst": "mean_worst_rank",
        "Queries_with_exact_ties": "exact_tie_queries",
    })
    write_csv_atomic(out / "controlled_retrieval_metrics.csv", metrics)

    per_query = pd.DataFrame({
        "row_index": np.arange(len(query_ids), dtype=np.int32),
        "video_id": query_ids,
        "control_positive_similarity": c_scores,
        "control_best_rank": c_best,
        "control_worst_rank": c_worst,
        "treatment_positive_similarity": t_scores,
        "treatment_best_rank": t_best,
        "treatment_worst_rank": t_worst,
        "control_reciprocal_rank": 1.0 / c_worst,
        "treatment_reciprocal_rank": 1.0 / t_worst,
        "rank_change_treatment_minus_control": t_worst - c_worst,
    })
    for cutoff in (1, 5, 10):
        per_query[f"control_R@{cutoff}"] = (c_worst <= cutoff).astype(np.int8)
        per_query[f"treatment_R@{cutoff}"] = (t_worst <= cutoff).astype(np.int8)
    write_csv_atomic(out / "controlled_per_query_results.csv", per_query)

    transition_rows = []
    for cutoff in (1, 5, 10):
        c_success, t_success = c_worst <= cutoff, t_worst <= cutoff
        transition_rows.append({
            "metric": f"Recall@{cutoff}",
            "both_success": int((c_success & t_success).sum()),
            "control_only": int((c_success & ~t_success).sum()),
            "treatment_only": int((~c_success & t_success).sum()),
            "neither_success": int((~c_success & ~t_success).sum()),
        })
    write_csv_atomic(out / "controlled_success_transitions.csv", pd.DataFrame(transition_rows))

    bootstrap_ci, permutation_tests = controlled_ablation_statistics(
        c_worst, t_worst, n_bootstrap=n_bootstrap,
        n_permutations=n_permutations, seed=seed,
    )
    write_csv_atomic(out / "paired_bootstrap_confidence_intervals.csv", bootstrap_ci)
    write_csv_atomic(out / "paired_permutation_holm_tests.csv", permutation_tests)

    similarity_path = out / "controlled_similarity_matrices.npz"
    temporary_similarity = out / "controlled_similarity_matrices.tmp.npz"
    np.savez_compressed(
        temporary_similarity,
        control_similarities=control_similarity,
        treatment_similarities=treatment_similarity,
    )
    temporary_similarity.replace(similarity_path)

    metadata = {
        "experiment": "Controlled Arabizi prefix ablation",
        "model_id": MODEL_ID,
        "num_queries": len(query_ids),
        "num_candidate_videos": len(video_ids),
        "embedding_dimension": int(control.shape[1]),
        "similarity_metric": "cosine similarity via dot product of L2-normalized vectors",
        "ground_truth": "matching video_id after exact ordered-index equality",
        "tie_policy": "best and conservative worst rank; inferential metrics use worst rank",
        "bootstrap_resamples": n_bootstrap,
        "permutation_tests": n_permutations,
        "permutation_test": "two-sided paired sign-flip",
        "multiple_testing_correction": "Holm-Bonferroni over four primary metrics",
        "random_seed": seed,
        "original_baseline_files_modified": False,
    }
    write_json_atomic(out / "controlled_retrieval_metadata.json", metadata)
    return {
        "metrics": out / "controlled_retrieval_metrics.csv",
        "per_query": out / "controlled_per_query_results.csv",
        "transitions": out / "controlled_success_transitions.csv",
        "bootstrap_ci": out / "paired_bootstrap_confidence_intervals.csv",
        "permutation_tests": out / "paired_permutation_holm_tests.csv",
        "similarities": similarity_path,
        "metadata": out / "controlled_retrieval_metadata.json",
    }
