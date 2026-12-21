"""Non-destructive integrity checks for paragraph text, model inputs, and ID indexes."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from . import LANGUAGES
from .io_utils import read_csv, write_csv_atomic, write_json_atomic
from .normalization import normalize_baseline_text

PARAGRAPH_COLUMNS = (
    "video_id",
    "split",
    "english_paragraph",
    "msa_paragraph",
    "palestinian_paragraph",
    "arabizi_clean_paragraph",
)
MODEL_INPUT_COLUMNS = ("video_id", *LANGUAGES)


def _nonempty(series: pd.Series) -> pd.Series:
    return series.notna() & series.astype("string").str.strip().ne("").fillna(False)


def audit_inputs(
    paragraph_csv: str | Path,
    *,
    model_input_csv: str | Path | None = None,
    text_index_csv: str | Path | None = None,
    video_index_csv: str | Path | None = None,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Audit the supplied 1-row-per-video paragraph subset without changing it."""
    paragraphs = read_csv(paragraph_csv)
    missing = [column for column in PARAGRAPH_COLUMNS if column not in paragraphs.columns]
    if missing:
        raise ValueError(f"Paragraph CSV is missing required columns: {missing}")

    checks: list[dict[str, Any]] = []

    def record(name: str, passed: bool, details: str = "") -> None:
        checks.append({"check": name, "status": "PASS" if passed else "FAIL", "details": details})

    raw_ids = paragraphs["video_id"]
    ids = raw_ids.fillna("").astype(str).str.strip()
    ids_present = bool(raw_ids.notna().all() and ids.ne("").all())
    ids_unique = bool(not ids.duplicated().any())
    record("video_id present", ids_present)
    record("video_id unique", ids_unique, f"duplicates={int(ids.duplicated().sum())}")
    split_values = paragraphs["split"].fillna("").astype(str).str.lower()
    single_test_split = bool(split_values.eq("test").all())
    record("all rows belong to held-out test split", single_test_split)

    nonempty_counts: dict[str, int] = {}
    for column in PARAGRAPH_COLUMNS[2:]:
        valid = _nonempty(paragraphs[column])
        nonempty_counts[column] = int(valid.sum())
        record(
            f"{column} complete",
            bool(valid.all()),
            f"nonempty={nonempty_counts[column]}/{len(paragraphs)}",
        )

    alignment: dict[str, bool] = {}
    normalization: dict[str, Any] | None = None
    paragraph_ids = ids.tolist()

    if model_input_csv:
        model_inputs = read_csv(model_input_csv)
        missing_model = [column for column in MODEL_INPUT_COLUMNS if column not in model_inputs.columns]
        if missing_model:
            raise ValueError(f"Model-input CSV is missing required columns: {missing_model}")
        model_ids = model_inputs["video_id"].fillna("").astype(str).str.strip().tolist()
        same_order = paragraph_ids == model_ids
        alignment["paragraph_to_model_input_order"] = same_order
        record("paragraph/model-input ID order", same_order)
        record("model-input IDs unique", bool(pd.Series(model_ids).is_unique))

        for language in LANGUAGES:
            valid = _nonempty(model_inputs[language])
            record(
                f"model input {language} complete",
                bool(valid.all()),
                f"nonempty={int(valid.sum())}/{len(model_inputs)}",
            )

        if "arabizi" in model_inputs and "arabizi_clean_paragraph" in paragraphs:
            reconstructed = paragraphs["arabizi_clean_paragraph"].fillna("").astype(str).map(
                normalize_baseline_text
            )
            actual = model_inputs["arabizi"].fillna("").astype(str)
            exact_count = int(reconstructed.eq(actual).sum())
            exact_match = exact_count == len(paragraphs) == len(model_inputs)
            record(
                "documented Arabizi normalization exactly reproduces model input",
                exact_match,
                f"exact={exact_count}/{len(paragraphs)}",
            )
            normalization = {
                "exact_matches": exact_count,
                "rows": int(len(paragraphs)),
                "exact_match": exact_match,
            }

    for label, path in (("text", text_index_csv), ("video", video_index_csv)):
        if path:
            index = read_csv(path)
            if "video_id" not in index.columns:
                raise ValueError(f"{label} index must include video_id")
            index_ids = index["video_id"].fillna("").astype(str).str.strip().tolist()
            same_order = paragraph_ids == index_ids
            alignment[f"paragraph_to_{label}_index_order"] = same_order
            record(f"paragraph/{label}-index ID order", same_order)
            record(f"{label}-index IDs unique", bool(pd.Series(index_ids).is_unique))

    report = {
        "dataset": str(paragraph_csv),
        "num_rows": int(len(paragraphs)),
        "unique_video_ids": int(ids.nunique()),
        "split_counts": split_values.value_counts().to_dict(),
        "nonempty_paragraph_counts": nonempty_counts,
        "normalization_check": normalization,
        "alignment_checks": alignment,
        "checks": checks,
        "passed": all(item["status"] == "PASS" for item in checks),
    }

    if output_dir:
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        write_json_atomic(output / "audit_summary.json", report)
        write_csv_atomic(output / "audit_checks.csv", pd.DataFrame(checks))
    return report
