"""Integration tests over the actual local research artifacts, when supplied."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from arabic_t2v.normalization import normalize_baseline_text

ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / "data" / "local"
pytestmark = pytest.mark.skipif(
    not (LOCAL / "dataset" / "didemo_ar_test_paragraphs_multilingual.csv").exists(),
    reason="local research data bundle is not present in a clean public clone",
)


def _rank_metrics(similarity: np.ndarray) -> dict[str, float]:
    positive = similarity[np.arange(len(similarity)), np.arange(len(similarity))]
    worst = (similarity >= positive[:, None]).sum(axis=1)
    return {
        "Recall@1": float(np.mean(worst <= 1)),
        "Recall@5": float(np.mean(worst <= 5)),
        "Recall@10": float(np.mean(worst <= 10)),
        "MRR": float(np.mean(1.0 / worst)),
    }


def test_real_dataset_and_embedding_alignment():
    dataset = pd.read_csv(LOCAL / "dataset/didemo_ar_test_paragraphs_multilingual.csv", dtype={"video_id": str})
    model_inputs = pd.read_csv(LOCAL / "dataset/model_input_texts.csv", dtype={"video_id": str})
    controlled = pd.read_csv(LOCAL / "dataset/controlled_prefix_ablation_inputs.csv", dtype={"video_id": str})
    text_index = pd.read_csv(LOCAL / "indices/text_embedding_index.csv", dtype={"video_id": str})
    video_index = pd.read_csv(LOCAL / "indices/video_embedding_index.csv", dtype={"video_id": str})

    assert dataset.shape == (1003, 13)
    assert dataset["video_id"].is_unique
    ids = dataset["video_id"].tolist()
    assert ids == model_inputs["video_id"].tolist() == text_index["video_id"].tolist()
    assert ids == video_index["video_id"].tolist() == controlled["video_id"].tolist()


def test_real_arabizi_baseline_reconstruction_is_exact():
    dataset = pd.read_csv(LOCAL / "dataset/didemo_ar_test_paragraphs_multilingual.csv")
    model_inputs = pd.read_csv(LOCAL / "dataset/model_input_texts.csv")
    rebuilt = dataset["arabizi_clean_paragraph"].fillna("").map(normalize_baseline_text)
    assert rebuilt.tolist() == model_inputs["arabizi"].fillna("").tolist()


def test_real_controlled_ablation_contains_990_changed_queries():
    controlled = pd.read_csv(LOCAL / "dataset/controlled_prefix_ablation_inputs.csv")
    changed = controlled["arabizi_control"].astype(str).ne(controlled["prefix_joined_variant"].astype(str))
    assert len(controlled) == 1003
    assert int(changed.sum()) == 990


def test_real_embedding_arrays_are_finite_and_unit_normalized():
    paths = [
        LOCAL / "embeddings" / f"text_embeddings_{language}.npy"
        for language in ("english", "msa", "palestinian", "arabizi")
    ] + [LOCAL / "embeddings/video_embeddings.npy"]
    for path in paths:
        array = np.load(path, mmap_mode="r")
        assert array.shape == (1003, 1024)
        assert np.isfinite(array).all()
        assert np.allclose(np.linalg.norm(array, axis=1), 1.0, atol=1e-3)


def test_real_multilingual_scores_reproduce_saved_metrics():
    metrics = pd.read_csv(LOCAL / "evaluation/multilingual/retrieval_metrics.csv").set_index("language")
    video = np.load(LOCAL / "embeddings/video_embeddings.npy").astype(np.float32)
    with np.load(LOCAL / "evaluation/multilingual/similarity_matrices.npz", allow_pickle=False) as saved:
        for language in ("english", "msa", "palestinian", "arabizi"):
            text = np.load(LOCAL / f"embeddings/text_embeddings_{language}.npy").astype(np.float32)
            similarity = text @ video.T
            assert np.allclose(similarity, saved[f"similarity_{language}"], atol=2e-6, rtol=1e-6)
            recomputed = _rank_metrics(similarity)
            row = metrics.loc[language]
            assert abs(recomputed["Recall@1"] * 100 - row["Recall@1_worst_%"]) < 1e-6
            assert abs(recomputed["Recall@5"] * 100 - row["Recall@5_worst_%"]) < 1e-6
            assert abs(recomputed["Recall@10"] * 100 - row["Recall@10_worst_%"]) < 1e-6
            assert abs(recomputed["MRR"] - row["MRR_worst"]) < 1e-7


def test_real_controlled_prefix_metrics_reproduce_similarity_matrices():
    metrics = pd.read_csv(LOCAL / "evaluation/controlled_prefix/controlled_retrieval_metrics.csv").set_index("condition")
    with np.load(LOCAL / "evaluation/controlled_prefix/controlled_similarity_matrices.npz", allow_pickle=False) as saved:
        for condition, key in (("Control", "control_similarities"), ("Treatment", "treatment_similarities")):
            recomputed = _rank_metrics(np.asarray(saved[key], dtype=np.float32))
            row = metrics.loc[condition]
            for name, value in recomputed.items():
                assert abs(value - float(row[name])) < 1e-9


def test_real_multilingual_pairwise_inference_table_has_24_comparisons():
    pairwise = pd.read_csv(
        LOCAL / "evaluation/multilingual/paired_permutation_holm_tests.csv"
    )
    assert len(pairwise) == 24
    assert pairwise["metric"].nunique() == 4
    assert pairwise["holm_adjusted_p"].between(0, 1).all()
    assert pairwise["significant_0.05"].astype(bool).sum() == 24
