import json

import numpy as np
import pandas as pd

from arabic_t2v.evaluation import evaluate_controlled_ablation_embeddings


def _normalized(rng, rows=12, dimension=16):
    values = rng.normal(size=(rows, dimension)).astype(np.float32)
    values /= np.linalg.norm(values, axis=1, keepdims=True)
    return values


def test_controlled_embedding_evaluation_writes_paired_outputs(tmp_path):
    rng = np.random.default_rng(7)
    control = _normalized(rng)
    treatment = _normalized(rng)
    videos = _normalized(rng)
    ids = [f"video-{index}" for index in range(len(videos))]

    control_path = tmp_path / "control.npy"
    treatment_path = tmp_path / "treatment.npy"
    video_path = tmp_path / "videos.npy"
    query_index = tmp_path / "query_index.csv"
    video_index = tmp_path / "video_index.csv"
    output = tmp_path / "results"

    np.save(control_path, control)
    np.save(treatment_path, treatment)
    np.save(video_path, videos)
    index_frame = pd.DataFrame({"row_index": range(len(ids)), "video_id": ids})
    index_frame.to_csv(query_index, index=False)
    index_frame.to_csv(video_index, index=False)

    paths = evaluate_controlled_ablation_embeddings(
        control_embeddings_file=control_path,
        treatment_embeddings_file=treatment_path,
        video_embeddings_file=video_path,
        query_index_csv=query_index,
        video_index_csv=video_index,
        output_dir=output,
        n_bootstrap=100,
        n_permutations=100,
        seed=13,
    )

    assert set(paths) == {
        "metrics", "per_query", "transitions", "bootstrap_ci",
        "permutation_tests", "similarities", "metadata",
    }
    metrics = pd.read_csv(paths["metrics"])
    assert metrics["condition"].tolist() == ["Control", "Treatment"]
    assert len(pd.read_csv(paths["per_query"])) == len(ids)
    assert len(pd.read_csv(paths["bootstrap_ci"])) == 4
    assert len(pd.read_csv(paths["permutation_tests"])) == 4
    assert len(pd.read_csv(paths["transitions"])) == 3
    with np.load(paths["similarities"], allow_pickle=False) as archive:
        assert archive["control_similarities"].shape == (len(ids), len(ids))
        assert archive["treatment_similarities"].shape == (len(ids), len(ids))
    metadata = json.loads(paths["metadata"].read_text())
    assert metadata["num_queries"] == len(ids)


def test_controlled_embedding_evaluation_rejects_mismatched_index_order(tmp_path):
    rng = np.random.default_rng(2)
    vectors = _normalized(rng, rows=4, dimension=16)
    for filename in ("control.npy", "treatment.npy", "videos.npy"):
        np.save(tmp_path / filename, vectors)

    pd.DataFrame({"video_id": ["a", "b", "c", "d"]}).to_csv(
        tmp_path / "query.csv", index=False
    )
    pd.DataFrame({"video_id": ["b", "a", "c", "d"]}).to_csv(
        tmp_path / "video.csv", index=False
    )

    try:
        evaluate_controlled_ablation_embeddings(
            control_embeddings_file=tmp_path / "control.npy",
            treatment_embeddings_file=tmp_path / "treatment.npy",
            video_embeddings_file=tmp_path / "videos.npy",
            query_index_csv=tmp_path / "query.csv",
            video_index_csv=tmp_path / "video.csv",
            output_dir=tmp_path / "results",
            n_bootstrap=10,
            n_permutations=10,
        )
    except ValueError as error:
        assert "index ID order differs" in str(error)
    else:
        raise AssertionError("Expected index-order validation to fail")


def test_cli_evaluate_ablation_entrypoint_smoke(tmp_path):
    from arabic_t2v.cli import main

    rng = np.random.default_rng(19)
    control = _normalized(rng, rows=6, dimension=12)
    treatment = _normalized(rng, rows=6, dimension=12)
    videos = _normalized(rng, rows=6, dimension=12)
    ids = [f"cli-video-{index}" for index in range(6)]

    np.save(tmp_path / "control.npy", control)
    np.save(tmp_path / "treatment.npy", treatment)
    np.save(tmp_path / "videos.npy", videos)
    index = pd.DataFrame({"row_index": range(6), "video_id": ids})
    index.to_csv(tmp_path / "query.csv", index=False)
    index.to_csv(tmp_path / "video.csv", index=False)

    exit_code = main([
        "evaluate-ablation",
        "--control-embeddings", str(tmp_path / "control.npy"),
        "--treatment-embeddings", str(tmp_path / "treatment.npy"),
        "--video-embeddings", str(tmp_path / "videos.npy"),
        "--query-index", str(tmp_path / "query.csv"),
        "--video-index", str(tmp_path / "video.csv"),
        "--output-dir", str(tmp_path / "cli-results"),
        "--bootstrap", "30",
        "--permutations", "40",
        "--seed", "7",
    ])

    assert exit_code == 0
    assert (tmp_path / "cli-results/controlled_retrieval_metrics.csv").exists()
    assert (tmp_path / "cli-results/paired_permutation_holm_tests.csv").exists()
