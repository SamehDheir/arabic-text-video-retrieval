"""Documented Arabizi normalization and the controlled prefix-joining intervention."""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path

import pandas as pd

from .io_utils import read_csv, write_csv_atomic

# This reproduces the baseline reconstruction audit in the supplied notebook.
_PREFIX_PATTERN = re.compile(
    r"(?<![A-Za-z0-9])(3al|el|w|b|l)-(?=[A-Za-z0-9])",
    flags=re.IGNORECASE,
)


def normalize_baseline_text(value: object) -> str:
    """Apply the documented text normalization.

    Operations, in order: Unicode NFC, lowercase, remove Arabic combining
    marks, preserve straight/curly apostrophes, replace other punctuation with
    spaces, and collapse repeated whitespace. Non-Arabic diacritics are kept.
    """
    text = unicodedata.normalize("NFC", str(value)).lower()
    output: list[str] = []
    for char in text:
        category = unicodedata.category(char)
        # Remove Arabic combining marks only. Preserve diacritics from other
        # scripts (for example, precomposed Latin transliteration characters).
        is_arabic_mark = category.startswith("M") and "ARABIC" in unicodedata.name(char, "")
        if is_arabic_mark:
            continue
        if char in ("'", "’"):
            output.append(char)
        elif category.startswith("P"):
            output.append(" ")
        else:
            output.append(char)
    return re.sub(r"\s+", " ", "".join(output)).strip()


def remove_selected_prefix_hyphens(value: object) -> str:
    """Join only el-, w-, b-, l-, and 3al- at token boundaries."""
    return _PREFIX_PATTERN.sub(r"\1", str(value))


def prepare_controlled_prefix_ablation(
    source_csv: str | Path,
    baseline_csv: str | Path,
    output_csv: str | Path,
    *,
    source_text_column: str = "arabizi_clean_paragraph",
    baseline_text_column: str = "arabizi",
) -> dict[str, int | float | str]:
    """Create a paired Control/Treatment CSV and refuse non-exact controls."""
    source = read_csv(source_csv)
    baseline = read_csv(baseline_csv)
    for name, frame, required in (
        ("source", source, ("video_id", source_text_column)),
        ("baseline", baseline, ("video_id", baseline_text_column)),
    ):
        missing = [column for column in required if column not in frame.columns]
        if missing:
            raise ValueError(f"{name} CSV is missing required columns: {missing}")
        if frame["video_id"].isna().any() or frame["video_id"].duplicated().any():
            raise ValueError(f"{name} CSV has missing or duplicate video_id values")

    if source["video_id"].tolist() != baseline["video_id"].tolist():
        raise ValueError("Source and baseline video_id order differs; align explicitly before proceeding")

    raw = source[source_text_column].fillna("").astype(str)
    baseline_text = baseline[baseline_text_column].fillna("").astype(str)
    reconstructed = raw.map(normalize_baseline_text)

    matches = reconstructed.eq(baseline_text)
    if not matches.all():
        mismatch_ids = source.loc[~matches, "video_id"].astype(str).head(10).tolist()
        raise ValueError(
            f"Control reconstruction failed: {int((~matches).sum())} mismatches. "
            f"First video IDs: {mismatch_ids}"
        )

    treatment = raw.map(
        lambda value: normalize_baseline_text(remove_selected_prefix_hyphens(value))
    )
    pattern_count = int(raw.map(lambda value: len(_PREFIX_PATTERN.findall(value))).sum())
    changed_count = int(treatment.ne(baseline_text).sum())

    result = pd.DataFrame(
        {
            "video_id": source["video_id"].astype(str),
            "arabizi_control": baseline_text,
            "prefix_joined_variant": treatment,
        }
    )
    write_csv_atomic(output_csv, result)
    return {
        "num_queries": int(len(result)),
        "control_exact_matches": int(matches.sum()),
        "control_match_percentage": float(matches.mean() * 100),
        "changed_queries": changed_count,
        "unchanged_queries": int(len(result) - changed_count),
        "targeted_prefix_hyphen_occurrences": pattern_count,
        "output_csv": str(output_csv),
    }
