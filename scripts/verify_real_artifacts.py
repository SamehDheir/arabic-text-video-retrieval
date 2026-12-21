#!/usr/bin/env python3
"""Verify the real local research bundle and reproduce its recorded retrieval metrics."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from arabic_t2v.normalization import normalize_baseline_text

LANGUAGES = ("english", "msa", "palestinian", "arabizi")
EXPECTED_ROWS = 1003
EXPECTED_DIMENSION = 1024


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_file(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Required research artifact not found: {path}")


def verify_matrix(array: np.ndarray, label: str, rows: int = EXPECTED_ROWS) -> tuple[float, float]:
    if array.shape != (rows, EXPECTED_DIMENSION):
        raise ValueError(f"{label}: expected {(rows, EXPECTED_DIMENSION)}, got {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError(f"{label}: found NaN or Inf")
    norms = np.linalg.norm(array, axis=1)
    if not np.allclose(norms, 1.0, atol=1e-3):
        raise ValueError(f"{label}: embeddings are not L2-normalized")
    return float(norms.min()), float(norms.max())


def rank_metrics(similarity: np.ndarray) -> dict[str, float]:
    positive = similarity[np.arange(len(similarity)), np.arange(len(similarity))]
    worst_rank = (similarity >= positive[:, None]).sum(axis=1)
    return {
        "Recall@1": float(np.mean(worst_rank <= 1)),
        "Recall@5": float(np.mean(worst_rank <= 5)),
        "Recall@10": float(np.mean(worst_rank <= 10)),
        "MRR": float(np.mean(1.0 / worst_rank)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data/local", help="Root of the local research artifact bundle")
    parser.add_argument(
        "--output",
        default="results/reference/real_artifact_verification.json",
        help="Path for the verification report JSON",
    )
    parser.add_argument(
        "--manifest",
        default="results/reference/local_artifact_sha256.csv",
        help="Path for a SHA-256 manifest of files under --data-dir",
    )
    args = parser.parse_args()

    root = Path(args.data_dir)
    checks: list[dict[str, object]] = []
    max_matrix_error: dict[str, float] = {}
    artifacts: list[Path] = []

    def check(name: str, passed: bool, details: str = "") -> None:
        checks.append({"check": name, "passed": bool(passed), "details": details})
        print(f"{'PASS' if passed else 'FAIL'}  {name}{(' — ' + details) if details else ''}")

    # Required source files and ordered indexes.
    required_paths = [
        root / "dataset/didemo_ar_test_paragraphs_multilingual.csv",
        root / "dataset/model_input_texts.csv",
        root / "dataset/controlled_prefix_ablation_inputs.csv",
        root / "indices/text_embedding_index.csv",
        root / "indices/video_embedding_index.csv",
        root / "metadata/text_embedding_metadata.json",
        root / "metadata/video_embedding_metadata.json",
        root / "metadata/retrieval_metadata.json",
        root / "video_audit/video_sampling_fallback_audit.csv",
        root / "evaluation/multilingual/retrieval_metrics.csv",
        root / "evaluation/multilingual/paired_permutation_holm_tests.csv",
        root / "evaluation/multilingual/similarity_matrices.npz",
        root / "evaluation/controlled_prefix/controlled_retrieval_metrics.csv",
        root / "evaluation/controlled_prefix/controlled_similarity_matrices.npz",
    ]
    for path in required_paths:
        require_file(path)
        artifacts.append(path)
    check("all required source, metadata, index, and evaluation files exist", True, f"files={len(required_paths)}")

    paragraphs = pd.read_csv(required_paths[0], dtype={"video_id": str})
    model_inputs = pd.read_csv(required_paths[1], dtype={"video_id": str})
    controlled_inputs = pd.read_csv(required_paths[2], dtype={"video_id": str})
    text_index = pd.read_csv(required_paths[3], dtype={"video_id": str})
    video_index = pd.read_csv(required_paths[4], dtype={"video_id": str})

    if "video_id" not in paragraphs.columns:
        raise ValueError("Paragraph dataset has no video_id column")
    ids = paragraphs["video_id"].astype(str).tolist()
    check("paragraph subset has 1,003 unique video IDs", len(ids) == EXPECTED_ROWS and len(set(ids)) == EXPECTED_ROWS)
    check("all paragraph records are from the test split", "split" in paragraphs and paragraphs["split"].astype(str).str.lower().eq("test").all())
    check(
        "paragraph, text input, and text index order match",
        ids == model_inputs["video_id"].astype(str).tolist() == text_index["video_id"].astype(str).tolist(),
    )
    check(
        "paragraph and video index order match",
        ids == video_index["video_id"].astype(str).tolist(),
    )

    # Exact Arabizi input reconstruction and controlled treatment audit.
    reconstructed = paragraphs["arabizi_clean_paragraph"].fillna("").astype(str).map(normalize_baseline_text)
    original_arabizi = model_inputs["arabizi"].fillna("").astype(str)
    exact_count = int(reconstructed.eq(original_arabizi).sum())
    check(
        "documented normalization reconstructs all stored Arabizi model inputs",
        exact_count == EXPECTED_ROWS,
        f"exact={exact_count}/{EXPECTED_ROWS}",
    )
    control_exact = controlled_inputs["arabizi_control"].astype(str).eq(original_arabizi)
    treatment_changed = controlled_inputs["arabizi_control"].astype(str).ne(
        controlled_inputs["prefix_joined_variant"].astype(str)
    )
    check("controlled Control exactly matches the original Arabizi input", bool(control_exact.all()))
    check("controlled prefix treatment changes 990 queries", int(treatment_changed.sum()) == 990, f"changed={int(treatment_changed.sum())}")
    check("controlled input IDs match the paragraph order", ids == controlled_inputs["video_id"].astype(str).tolist())

    # Load and validate all real embedding matrices.
    text_arrays: dict[str, np.ndarray] = {}
    embedding_files = [root / f"embeddings/text_embeddings_{language}.npy" for language in LANGUAGES]
    embedding_files.append(root / "embeddings/video_embeddings.npy")
    for path in embedding_files:
        require_file(path)
        artifacts.append(path)

    for language in LANGUAGES:
        path = root / f"embeddings/text_embeddings_{language}.npy"
        array = np.load(path, mmap_mode="r")
        minimum, maximum = verify_matrix(array, f"{language} text embeddings")
        check(
            f"{language} text embeddings have expected shape, finite values, and unit norms",
            True,
            f"shape={array.shape}; norms={minimum:.7f}..{maximum:.7f}",
        )
        text_arrays[language] = np.asarray(array, dtype=np.float32)

    video_embeddings = np.asarray(
        np.load(root / "embeddings/video_embeddings.npy", mmap_mode="r"),
        dtype=np.float32,
    )
    minimum, maximum = verify_matrix(video_embeddings, "video embeddings")
    check("video embeddings have expected shape, finite values, and unit norms", True, f"shape={video_embeddings.shape}; norms={minimum:.7f}..{maximum:.7f}")

    # Validate the recomputed six-pair x four-metric inferential table.
    main_pairwise = pd.read_csv(root / "evaluation/multilingual/paired_permutation_holm_tests.csv")
    expected_pairs = {
        ("english", "msa"),
        ("english", "palestinian"),
        ("english", "arabizi"),
        ("msa", "palestinian"),
        ("msa", "arabizi"),
        ("palestinian", "arabizi"),
    }
    observed_pairs = set(zip(main_pairwise["language_A"], main_pairwise["language_B"]))
    check(
        "multilingual paired test table contains all 24 pair/metric comparisons",
        len(main_pairwise) == 24
        and observed_pairs == expected_pairs
        and main_pairwise["metric"].nunique() == 4,
        f"rows={len(main_pairwise)}; unique_pairs={len(observed_pairs)}",
    )

    # Recompute all multilingual matrices and the saved metrics from the true arrays.
    recorded_metrics = pd.read_csv(root / "evaluation/multilingual/retrieval_metrics.csv").set_index("language")
    matrix_archive_path = root / "evaluation/multilingual/similarity_matrices.npz"
    with np.load(matrix_archive_path, allow_pickle=False) as archive:
        for language in LANGUAGES:
            key = f"similarity_{language}"
            if key not in archive:
                raise KeyError(f"Missing {key} in multilingual similarity archive")
            recomputed = text_arrays[language] @ video_embeddings.T
            saved = np.asarray(archive[key], dtype=np.float32)
            matrix_error = float(np.max(np.abs(recomputed - saved)))
            max_matrix_error[language] = matrix_error
            matrix_match = np.allclose(recomputed, saved, atol=2e-6, rtol=1e-6)
            check(f"{language} similarity matrix is reproduced from the real embeddings", bool(matrix_match), f"max_abs_error={matrix_error:.3g}")

            metrics = rank_metrics(recomputed)
            row = recorded_metrics.loc[language]
            column_map = {
                "Recall@1": "Recall@1_worst_%",
                "Recall@5": "Recall@5_worst_%",
                "Recall@10": "Recall@10_worst_%",
                "MRR": "MRR_worst",
            }
            for name, column in column_map.items():
                observed = metrics[name] * (100.0 if name.startswith("Recall") else 1.0)
                expected = float(row[column])
                check(
                    f"{language} {name} reproduces the recorded metric",
                    abs(observed - expected) < 1e-6,
                    f"recomputed={observed:.9f}; recorded={expected:.9f}",
                )

    # Recompute controlled metrics directly from the recorded true similarity matrices.
    controlled_archive_path = root / "evaluation/controlled_prefix/controlled_similarity_matrices.npz"
    with np.load(controlled_archive_path, allow_pickle=False) as archive:
        control_similarity = np.asarray(archive["control_similarities"], dtype=np.float32)
        treatment_similarity = np.asarray(archive["treatment_similarities"], dtype=np.float32)
    check(
        "controlled Control/Treatment similarity matrices are finite and square",
        control_similarity.shape == (EXPECTED_ROWS, EXPECTED_ROWS)
        and treatment_similarity.shape == control_similarity.shape
        and np.isfinite(control_similarity).all()
        and np.isfinite(treatment_similarity).all(),
    )
    recorded_control = pd.read_csv(
        root / "evaluation/controlled_prefix/controlled_retrieval_metrics.csv"
    ).set_index("condition")
    for label, matrix in (("Control", control_similarity), ("Treatment", treatment_similarity)):
        metrics = rank_metrics(matrix)
        row = recorded_control.loc[label]
        for metric_name, observed in metrics.items():
            expected = float(row[metric_name])
            check(
                f"controlled {label} {metric_name} reproduces the saved result",
                abs(observed - expected) < 1e-9,
                f"recomputed={observed:.9f}; recorded={expected:.9f}",
            )

    # Hash every file in the provided local data bundle for provenance.
    for path in sorted(root.rglob("*")):
        if path.is_file():
            artifacts.append(path)
    unique_artifacts = sorted(set(path.resolve() for path in artifacts))
    manifest_rows = [
        {
            "relative_path": path.relative_to(root.resolve()).as_posix(),
            "size_bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        for path in unique_artifacts
        if path.is_relative_to(root.resolve())
    ]
    manifest_path = Path(args.manifest)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(manifest_rows).to_csv(manifest_path, index=False)

    failures = [item for item in checks if not item["passed"]]
    report = {
        "data_root": str(root),
        "checks_total": len(checks),
        "checks_passed": len(checks) - len(failures),
        "checks_failed": len(failures),
        "checks": checks,
        "max_similarity_matrix_absolute_error": max_matrix_error,
        "sha256_manifest": str(manifest_path),
        "notes": [
            "Historical multilingual text metadata does not identify an immutable model revision and reports float16 inference; the original text-embedding extraction cell is not present in the supplied 39-cell notebook.",
            "Historical video metadata records float32 model parameters but no immutable model revision.",
            "The controlled-prefix similarity matrices and evaluation outputs are supplied; the paired Control/Treatment text embedding vectors are not.",
            "The local artifact bundle is excluded from public Git by default. Check all source-data and derived-artifact terms before any redistribution.",
        ],
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSummary: {report['checks_passed']}/{report['checks_total']} checks passed")
    print(f"SHA-256 manifest: {manifest_path}")
    print(f"Verification report: {output_path}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
