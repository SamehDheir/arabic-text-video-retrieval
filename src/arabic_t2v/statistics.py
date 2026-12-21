"""Paired bootstrap, paired sign-flip permutation tests, and Holm correction."""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd

METRIC_NAMES = ("Recall@1", "Recall@5", "Recall@10", "MRR")


def holm_adjust(p_values: np.ndarray | list[float]) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values, returned in original input order."""
    p = np.asarray(p_values, dtype=float)
    if p.ndim != 1 or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("p_values must be a finite 1D array in [0, 1]")
    if len(p) == 0:
        return p.copy()
    order = np.argsort(p)
    sorted_p = p[order]
    adjusted_sorted = (len(p) - np.arange(len(p))) * sorted_p
    adjusted_sorted = np.maximum.accumulate(adjusted_sorted)
    adjusted_sorted = np.minimum(adjusted_sorted, 1.0)
    adjusted = np.empty_like(p)
    adjusted[order] = adjusted_sorted
    return adjusted


def paired_bootstrap_difference(
    differences: np.ndarray,
    *,
    n_resamples: int = 10_000,
    seed: int = 42,
    batch_size: int = 1_000,
) -> tuple[float, float, float]:
    values = np.asarray(differences, dtype=np.float64)
    if values.ndim != 1 or len(values) == 0:
        raise ValueError("differences must be a nonempty 1D array")
    if n_resamples < 1 or batch_size < 1:
        raise ValueError("n_resamples and batch_size must be positive")
    if not np.isfinite(values).all():
        raise ValueError("differences contain NaN or Inf")
    rng = np.random.default_rng(seed)
    draws = np.empty(n_resamples, dtype=np.float64)
    for start in range(0, n_resamples, batch_size):
        end = min(start + batch_size, n_resamples)
        indices = rng.integers(0, len(values), size=(end - start, len(values)))
        draws[start:end] = values[indices].mean(axis=1)
    lower, upper = np.quantile(draws, [0.025, 0.975])
    return float(values.mean()), float(lower), float(upper)


def paired_sign_flip_test(
    differences: np.ndarray,
    *,
    n_permutations: int = 10_000,
    seed: int = 42,
    batch_size: int = 1_000,
) -> float:
    """Two-sided paired sign-flip permutation test with +1 finite-sample correction."""
    values = np.asarray(differences, dtype=np.float32)
    if values.ndim != 1 or len(values) == 0:
        raise ValueError("differences must be a nonempty 1D array")
    if n_permutations < 1 or batch_size < 1:
        raise ValueError("n_permutations and batch_size must be positive")
    if not np.isfinite(values).all():
        raise ValueError("differences contain NaN or Inf")
    rng = np.random.default_rng(seed)
    observed = float(values.mean())
    extreme = 0
    for start in range(0, n_permutations, batch_size):
        size = min(batch_size, n_permutations - start)
        signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(size, len(values)))
        statistics = (signs @ values) / len(values)
        extreme += int(np.sum(np.abs(statistics) >= abs(observed)))
    return float((extreme + 1) / (n_permutations + 1))


def per_query_metric_arrays(
    rank_frame: pd.DataFrame,
    languages: tuple[str, ...],
) -> dict[str, dict[str, np.ndarray]]:
    """Build paired metric arrays after enforcing identical query order per language."""
    required = {"language", "row_index", "video_id", "worst_rank"}
    missing = required.difference(rank_frame.columns)
    if missing:
        raise ValueError(f"Rank table is missing required columns: {sorted(missing)}")

    result: dict[str, dict[str, np.ndarray]] = {}
    reference_ids: list[str] | None = None
    reference_rows: list[int] | None = None

    for language in languages:
        subset = rank_frame.loc[
            rank_frame["language"] == language,
            ["row_index", "video_id", "worst_rank"],
        ].copy()
        if subset.empty:
            raise ValueError(f"No rank rows found for language {language!r}")
        if subset["video_id"].duplicated().any() or subset["row_index"].duplicated().any():
            raise ValueError(f"Duplicate query IDs or row indexes found for {language}")
        subset = subset.sort_values("row_index", kind="stable")
        row_ids = subset["row_index"].astype(int).tolist()
        video_ids = subset["video_id"].astype(str).tolist()
        if row_ids != list(range(len(row_ids))):
            raise ValueError(f"row_index must be contiguous from zero for {language}")
        if reference_ids is None:
            reference_ids = video_ids
            reference_rows = row_ids
        elif video_ids != reference_ids or row_ids != reference_rows:
            raise ValueError(f"Query order differs across language conditions at {language}")

        worst = subset["worst_rank"].to_numpy(dtype=np.float64)
        if np.any(~np.isfinite(worst)) or np.any((worst < 1) | (worst > len(worst))):
            raise ValueError(f"Invalid worst ranks for {language}")
        result[language] = {
            "Recall@1": (worst <= 1).astype(np.float64) * 100.0,
            "Recall@5": (worst <= 5).astype(np.float64) * 100.0,
            "Recall@10": (worst <= 10).astype(np.float64) * 100.0,
            "MRR": 1.0 / worst,
        }
    return result


def analyze_language_pairs(
    rank_frame: pd.DataFrame,
    languages: tuple[str, ...],
    *,
    n_bootstrap: int = 10_000,
    n_permutations: int = 10_000,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run paired query-level comparisons for all language pairs and metrics."""
    if len(languages) < 2 or len(set(languages)) != len(languages):
        raise ValueError("At least two unique language conditions are required")
    if n_bootstrap < 1 or n_permutations < 1:
        raise ValueError("Bootstrap and permutation counts must be positive")

    values = per_query_metric_arrays(rank_frame, languages)
    n_queries = len(next(iter(values.values()))[METRIC_NAMES[0]])
    rng = np.random.default_rng(seed)
    bootstrap_distributions: dict[str, dict[str, np.ndarray]] = {
        language: {metric: np.empty(n_bootstrap, dtype=np.float64) for metric in METRIC_NAMES}
        for language in languages
    }

    batch_size = 1_000
    for start in range(0, n_bootstrap, batch_size):
        end = min(start + batch_size, n_bootstrap)
        indices = rng.integers(0, n_queries, size=(end - start, n_queries), dtype=np.int32)
        for language in languages:
            for metric in METRIC_NAMES:
                arr = values[language][metric]
                bootstrap_distributions[language][metric][start:end] = arr[indices].mean(axis=1)

    ci_rows: list[dict[str, object]] = []
    for language in languages:
        for metric in METRIC_NAMES:
            distribution = bootstrap_distributions[language][metric]
            lower, upper = np.quantile(distribution, [0.025, 0.975])
            ci_rows.append(
                {
                    "language": language,
                    "metric": metric,
                    "observed_value": float(values[language][metric].mean()),
                    "CI_95_lower": float(lower),
                    "CI_95_upper": float(upper),
                    "bootstrap_resamples": n_bootstrap,
                }
            )

    rows: list[dict[str, object]] = []
    for pair_index, (lang_a, lang_b) in enumerate(combinations(languages, 2)):
        for metric_index, metric in enumerate(METRIC_NAMES):
            difference = values[lang_a][metric] - values[lang_b][metric]
            difference_distribution = (
                bootstrap_distributions[lang_a][metric]
                - bootstrap_distributions[lang_b][metric]
            )
            lower, upper = np.quantile(difference_distribution, [0.025, 0.975])
            p_value = paired_sign_flip_test(
                difference,
                n_permutations=n_permutations,
                seed=seed + 100 + pair_index * len(METRIC_NAMES) + metric_index,
            )
            rows.append(
                {
                    "language_A": lang_a,
                    "language_B": lang_b,
                    "metric": metric,
                    "difference_A_minus_B": float(difference.mean()),
                    "paired_CI_95_lower": float(lower),
                    "paired_CI_95_upper": float(upper),
                    "permutation_p_value": p_value,
                    "permutation_samples": n_permutations,
                }
            )
    result = pd.DataFrame(rows)
    result["holm_adjusted_p"] = holm_adjust(result["permutation_p_value"].to_numpy())
    result["significant_0.05"] = result["holm_adjusted_p"] < 0.05
    return result, pd.DataFrame(ci_rows)


def controlled_ablation_statistics(
    control_worst: np.ndarray,
    treatment_worst: np.ndarray,
    *,
    n_bootstrap: int = 10_000,
    n_permutations: int = 50_000,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Paired bootstrap CIs and sign-flip tests for Control vs Treatment."""
    control_worst = np.asarray(control_worst, dtype=np.int32)
    treatment_worst = np.asarray(treatment_worst, dtype=np.int32)
    if control_worst.ndim != 1 or control_worst.shape != treatment_worst.shape or len(control_worst) == 0:
        raise ValueError("Control and treatment rank arrays must be matching nonempty vectors")
    if np.any(control_worst < 1) or np.any(treatment_worst < 1):
        raise ValueError("Ranks must be one-based positive integers")
    if n_bootstrap < 1 or n_permutations < 1:
        raise ValueError("Bootstrap and permutation counts must be positive")

    control_values = np.column_stack(
        [control_worst <= 1, control_worst <= 5, control_worst <= 10, 1.0 / control_worst]
    ).astype(np.float64)
    treatment_values = np.column_stack(
        [treatment_worst <= 1, treatment_worst <= 5, treatment_worst <= 10, 1.0 / treatment_worst]
    ).astype(np.float64)
    difference_values = treatment_values - control_values
    rng = np.random.default_rng(seed)

    boot_control = np.empty((n_bootstrap, 4), dtype=np.float64)
    boot_treatment = np.empty((n_bootstrap, 4), dtype=np.float64)
    boot_difference = np.empty((n_bootstrap, 4), dtype=np.float64)
    for start in range(0, n_bootstrap, 1_000):
        end = min(start + 1_000, n_bootstrap)
        query_indices = rng.integers(0, len(control_worst), size=(end - start, len(control_worst)))
        boot_control[start:end] = control_values[query_indices].mean(axis=1)
        boot_treatment[start:end] = treatment_values[query_indices].mean(axis=1)
        boot_difference[start:end] = difference_values[query_indices].mean(axis=1)

    observed = difference_values.mean(axis=0)
    extreme = np.zeros(4, dtype=np.int64)
    completed = 0
    difference_float32 = difference_values.astype(np.float32)
    while completed < n_permutations:
        size = min(1_000, n_permutations - completed)
        signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(size, len(control_worst)))
        statistics = (signs @ difference_float32) / len(control_worst)
        extreme += (np.abs(statistics) >= np.abs(observed)[None, :]).sum(axis=0)
        completed += size

    raw_p = (extreme + 1) / (n_permutations + 1)
    adjusted_p = holm_adjust(raw_p)
    scales = np.asarray([100.0, 100.0, 100.0, 1.0])
    confidence_rows: list[dict[str, object]] = []
    for index, metric in enumerate(METRIC_NAMES):
        control_lower, control_upper = np.quantile(boot_control[:, index], [0.025, 0.975])
        treatment_lower, treatment_upper = np.quantile(boot_treatment[:, index], [0.025, 0.975])
        difference_lower, difference_upper = np.quantile(boot_difference[:, index], [0.025, 0.975])
        scale = scales[index]
        confidence_rows.append(
            {
                "metric": metric,
                "control_estimate": float(control_values[:, index].mean() * scale),
                "control_CI_lower": float(control_lower * scale),
                "control_CI_upper": float(control_upper * scale),
                "treatment_estimate": float(treatment_values[:, index].mean() * scale),
                "treatment_CI_lower": float(treatment_lower * scale),
                "treatment_CI_upper": float(treatment_upper * scale),
                "treatment_minus_control": float(observed[index] * scale),
                "difference_CI_lower": float(difference_lower * scale),
                "difference_CI_upper": float(difference_upper * scale),
                "unit": "percentage points" if index < 3 else "MRR points",
                "bootstrap_resamples": n_bootstrap,
            }
        )
    tests = pd.DataFrame(
        {
            "metric": METRIC_NAMES,
            "mean_difference_treatment_minus_control": observed * scales,
            "raw_p_value": raw_p,
            "holm_adjusted_p_value": adjusted_p,
            "permutations": n_permutations,
            "significant_at_0_05": adjusted_p < 0.05,
        }
    )
    return pd.DataFrame(confidence_rows), tests
