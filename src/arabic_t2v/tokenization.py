"""Tokenizer-fragmentation diagnostics for multilingual paragraph inputs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from . import LANGUAGES, MODEL_ID, MODEL_REVISION
from .io_utils import read_csv, write_csv_atomic, write_json_atomic


def analyze_tokenization(
    model_input_csv: str | Path,
    rank_csv: str | Path,
    output_dir: str | Path,
    *,
    revision: str = MODEL_REVISION,
    max_length: int | None = None,
) -> dict[str, Path]:
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("Install the 'model' extra to run tokenizer diagnostics") from exc

    inputs = read_csv(model_input_csv)
    ranks = read_csv(rank_csv)
    required_input = {"video_id", *LANGUAGES}
    missing_input = required_input.difference(inputs.columns)
    if missing_input:
        raise ValueError(f"Model-input CSV is missing columns: {sorted(missing_input)}")
    required_ranks = {"language", "video_id", "worst_rank"}
    missing_ranks = required_ranks.difference(ranks.columns)
    if missing_ranks:
        raise ValueError(f"Rank CSV is missing columns: {sorted(missing_ranks)}")
    expected_ids = inputs["video_id"].astype(str).tolist()
    if any(not value.strip() for value in expected_ids) or len(expected_ids) != len(set(expected_ids)):
        raise ValueError("Model-input video_id values must be nonempty and unique")
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID, revision=revision, trust_remote_code=True
    )
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    rank_map: dict[str, pd.DataFrame] = {}
    for language in LANGUAGES:
        subset = ranks.loc[ranks["language"] == language].copy()
        if subset.empty:
            raise ValueError(f"No rank rows found for {language}")
        if subset["video_id"].duplicated().any():
            raise ValueError(f"Duplicate video_id ranks found for {language}")
        if "row_index" in subset.columns:
            subset = subset.sort_values("row_index", kind="stable")
        rank_ids = subset["video_id"].astype(str).tolist()
        if rank_ids != expected_ids:
            raise ValueError(f"Rank query IDs/order differ from model inputs for {language}")
        rank_map[language] = subset.set_index("video_id")

    rows: list[dict[str, object]] = []
    for language in LANGUAGES:
        if language not in inputs:
            raise ValueError(f"Missing {language} text column")
        for video_id, text in zip(inputs["video_id"].astype(str), inputs[language].astype(str)):
            words = text.split()
            encoded = tokenizer(text, add_special_tokens=False, truncation=False)
            ids = encoded["input_ids"]
            record: dict[str, object] = {
                "video_id": video_id,
                "language": language,
                "word_count": len(words),
                "character_count": len(text),
                "subword_tokens": len(ids),
                "subwords_per_word": len(ids) / max(1, len(words)),
                "characters_per_word": len(text) / max(1, len(words)),
                "digits_per_100_chars": sum(ch.isdigit() for ch in text) / max(1, len(text)) * 100,
                "digit_words_pct": sum(any(ch.isdigit() for ch in word) for word in words) / max(1, len(words)) * 100,
            }
            if max_length is not None:
                record["exceeds_max_length"] = len(ids) > max_length
            rank_row = rank_map[language]
            record["worst_rank"] = float(rank_row.loc[video_id, "worst_rank"]) if video_id in rank_row.index else np.nan
            rows.append(record)

    detail = pd.DataFrame(rows)
    summary = detail.groupby("language", as_index=False).agg(
        queries=("video_id", "count"),
        avg_words=("word_count", "mean"),
        avg_subword_tokens=("subword_tokens", "mean"),
        subwords_per_word=("subwords_per_word", "mean"),
        avg_characters=("character_count", "mean"),
        avg_digits_per_100_chars=("digits_per_100_chars", "mean"),
    )

    diagnostic_features = [
        "word_count", "subword_tokens", "subwords_per_word",
        "characters_per_word", "digits_per_100_chars", "digit_words_pct",
    ]
    corr_rows: list[dict[str, object]] = []
    arabizi = detail.loc[detail["language"] == "arabizi"]
    for feature in diagnostic_features:
        valid = arabizi[[feature, "worst_rank"]].dropna()
        if len(valid) >= 3 and valid[feature].nunique() > 1 and valid["worst_rank"].nunique() > 1:
            rho, p_value = spearmanr(valid[feature], valid["worst_rank"])
        else:
            rho, p_value = np.nan, np.nan
        corr_rows.append({"feature": feature, "spearman_rho": rho, "p_value": p_value, "n": len(valid)})

    per_query_path = out / "tokenization_per_query.csv"
    summary_path = out / "tokenization_language_summary.csv"
    corr_path = out / "arabizi_tokenization_correlations.csv"
    metadata_path = out / "tokenization_metadata.json"
    write_csv_atomic(per_query_path, detail)
    write_csv_atomic(summary_path, summary)
    write_csv_atomic(corr_path, pd.DataFrame(corr_rows))
    write_json_atomic(metadata_path, {
        "model_id": MODEL_ID,
        "model_revision": revision,
        "tokenizer_class": type(tokenizer).__name__,
        "num_texts": int(len(detail)),
        "languages": list(LANGUAGES),
        "truncation_applied": False,
        "note": "Tokenizer fragmentation diagnostics are descriptive; correlations do not establish causation.",
    })
    return {"per_query": per_query_path, "summary": summary_path, "correlations": corr_path, "metadata": metadata_path}
