"""Pinned-revision Clipstral text/video embedding extraction with resumable checkpoints."""

from __future__ import annotations

import gc
import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from . import EMBEDDING_DIMENSION, MODEL_ID, MODEL_REVISION
from .io_utils import read_csv, write_csv_atomic, write_json_atomic

CHECKPOINT_SCHEMA_VERSION = 3


def _require_positive(**values: int) -> None:
    invalid = {name: value for name, value in values.items() if value < 1}
    if invalid:
        raise ValueError(f"These parameters must be positive integers: {invalid}")


def load_clipstral(
    revision: str = MODEL_REVISION,
    device: str | None = None,
    image_size: int = 224,
):
    """Load the exact same pinned model revision for model, tokenizer, and processor."""
    try:
        import torch
        import transformers
        from transformers import AutoImageProcessor, AutoModel, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "Install the 'model' extra and a compatible PyTorch build to extract embeddings."
        ) from exc

    if not revision:
        raise ValueError("An immutable Hugging Face model revision is required")
    _require_positive(image_size=image_size)
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model = AutoModel.from_pretrained(
        MODEL_ID,
        revision=revision,
        trust_remote_code=True,
        dtype=torch.float32,
        low_cpu_mem_usage=True,
    ).eval().to(device)
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID,
        revision=revision,
        trust_remote_code=True,
    )
    processor = AutoImageProcessor.from_pretrained(
        MODEL_ID,
        revision=revision,
        trust_remote_code=True,
        size=image_size,
    )
    return model, tokenizer, processor, torch.device(device)




def _sha256_strings(values: Iterable[str]) -> str:
    """Hash an ordered sequence of strings without delimiter ambiguity."""
    digest = hashlib.sha256()
    for value in values:
        encoded = str(value).encode("utf-8")
        digest.update(len(encoded).to_bytes(8, byteorder="big"))
        digest.update(encoded)
    return digest.hexdigest()


def _video_stat_signature(paths: Iterable[Path]) -> str:
    """Fast source fingerprint from ordered names, sizes, and modification times."""
    records = []
    for path in paths:
        stat = path.stat()
        records.append(f"{path.name}\0{stat.st_size}\0{stat.st_mtime_ns}")
    return _sha256_strings(records)


def _atomic_checkpoint(path: Path, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)


def _validate_embedding_matrix(
    embeddings: np.ndarray,
    *,
    expected_rows: int,
    label: str,
) -> None:
    if embeddings.shape != (expected_rows, EMBEDDING_DIMENSION):
        raise ValueError(
            f"{label} has shape {embeddings.shape}; expected "
            f"({expected_rows}, {EMBEDDING_DIMENSION})"
        )
    if not np.isfinite(embeddings).all():
        raise ValueError(f"{label} contains NaN or Inf")
    norms = np.linalg.norm(embeddings, axis=1)
    if not np.allclose(norms, 1.0, atol=1e-3):
        raise ValueError(f"{label} is not L2-normalized (norm range {norms.min()}..{norms.max()})")


def extract_text_embeddings(
    input_csv: str | Path,
    output_dir: str | Path,
    *,
    text_columns: Iterable[str] = ("english", "msa", "palestinian", "arabizi"),
    revision: str = MODEL_REVISION,
    batch_size: int = 16,
    chunk_size: int = 80,
    max_length: int = 512,
    device: str | None = None,
) -> dict[str, Path]:
    """Extract L2-normalized text vectors and resumable, revision-checked chunks."""
    import torch
    import transformers

    columns = tuple(text_columns)
    if not columns or len(set(columns)) != len(columns):
        raise ValueError("text_columns must contain unique, nonempty column names")
    _require_positive(batch_size=batch_size, chunk_size=chunk_size, max_length=max_length)

    frame = read_csv(input_csv)
    required = ["video_id", *columns]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"Text input CSV is missing columns: {missing}")
    if frame["video_id"].isna().any():
        raise ValueError("Text input CSV contains missing video_id values")
    ids = frame["video_id"].astype(str).tolist()
    if any(not value.strip() for value in ids) or len(set(ids)) != len(ids):
        raise ValueError("video_id values must be nonempty and unique")
    for column in columns:
        if frame[column].isna().any() or frame[column].astype(str).str.strip().eq("").any():
            raise ValueError(f"Text column {column!r} contains blank values")

    model, tokenizer, _, torch_device = load_clipstral(revision, device=device)
    model_dtype = str(next(model.parameters()).dtype)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, Path] = {}

    for column in columns:
        texts = frame[column].astype(str).tolist()
        checkpoint_dir = output / "checkpoints" / column
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        for chunk_id, start in enumerate(range(0, len(texts), chunk_size)):
            end = min(start + chunk_size, len(texts))
            expected_ids = ids[start:end]
            input_signature = _sha256_strings([column, *expected_ids, *texts[start:end]])
            checkpoint = checkpoint_dir / f"chunk_{chunk_id:04d}.npz"

            if checkpoint.exists():
                with np.load(checkpoint, allow_pickle=False) as saved:
                    if int(saved["schema_version"].item()) != CHECKPOINT_SCHEMA_VERSION:
                        raise ValueError(f"Checkpoint schema mismatch; remove and regenerate: {checkpoint}")
                    if saved["video_ids"].astype(str).tolist() != expected_ids:
                        raise ValueError(f"Checkpoint ID mismatch: {checkpoint}")
                    if str(saved["revision"].item()) != revision:
                        raise ValueError(f"Checkpoint model revision mismatch: {checkpoint}")
                    if int(saved["max_length"].item()) != max_length:
                        raise ValueError(f"Checkpoint max_length mismatch: {checkpoint}")
                    if int(saved["batch_size"].item()) != batch_size:
                        raise ValueError(f"Checkpoint batch-size mismatch: {checkpoint}")
                    if str(saved["input_signature"].item()) != input_signature:
                        raise ValueError(f"Checkpoint input-text signature mismatch: {checkpoint}")
                    embeddings = saved["embeddings"].astype(np.float32)
                _validate_embedding_matrix(
                    embeddings,
                    expected_rows=len(expected_ids),
                    label=f"Text checkpoint {checkpoint}",
                )
                continue

            chunk_batches: list[np.ndarray] = []
            for batch_start in range(start, end, batch_size):
                batch_end = min(batch_start + batch_size, end)
                encoded = tokenizer(
                    texts[batch_start:batch_end],
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                    return_tensors="pt",
                )
                input_ids = encoded["input_ids"].to(torch_device)
                attention_mask = encoded["attention_mask"].to(torch_device)
                with torch.inference_mode():
                    features = model.get_text_features(
                        input_ids,
                        attention_mask,
                        normalize=True,
                    )
                values = features.detach().float().cpu().numpy().astype(np.float32, copy=False)
                _validate_embedding_matrix(
                    values,
                    expected_rows=batch_end - batch_start,
                    label=f"{column} text batch",
                )
                chunk_batches.append(values)
                del encoded, input_ids, attention_mask, features

            matrix = np.concatenate(chunk_batches, axis=0).astype(np.float32, copy=False)
            _validate_embedding_matrix(matrix, expected_rows=len(expected_ids), label=f"{column} chunk")
            _atomic_checkpoint(
                checkpoint,
                schema_version=np.asarray(CHECKPOINT_SCHEMA_VERSION),
                video_ids=np.asarray(expected_ids, dtype=str),
                embeddings=matrix,
                revision=np.asarray(revision),
                max_length=np.asarray(max_length),
                batch_size=np.asarray(batch_size),
                input_signature=np.asarray(input_signature),
            )
            del matrix, chunk_batches
            gc.collect()
            if torch_device.type == "cuda":
                torch.cuda.empty_cache()

        chunk_matrices: list[np.ndarray] = []
        for chunk_id, start in enumerate(range(0, len(ids), chunk_size)):
            end = min(start + chunk_size, len(ids))
            checkpoint = checkpoint_dir / f"chunk_{chunk_id:04d}.npz"
            with np.load(checkpoint, allow_pickle=False) as saved:
                if int(saved["schema_version"].item()) != CHECKPOINT_SCHEMA_VERSION:
                    raise ValueError(f"Checkpoint schema mismatch: {checkpoint}")
                if saved["video_ids"].astype(str).tolist() != ids[start:end]:
                    raise ValueError(f"Checkpoint order mismatch: {checkpoint}")
                if str(saved["revision"].item()) != revision:
                    raise ValueError(f"Checkpoint revision mismatch: {checkpoint}")
                if int(saved["max_length"].item()) != max_length:
                    raise ValueError(f"Checkpoint max_length mismatch: {checkpoint}")
                if int(saved["batch_size"].item()) != batch_size:
                    raise ValueError(f"Checkpoint batch-size mismatch: {checkpoint}")
                expected_signature = _sha256_strings([column, *ids[start:end], *texts[start:end]])
                if str(saved["input_signature"].item()) != expected_signature:
                    raise ValueError(f"Checkpoint input-text signature mismatch: {checkpoint}")
                chunk_matrix = saved["embeddings"].astype(np.float32)
            _validate_embedding_matrix(chunk_matrix, expected_rows=end - start, label=f"{column} merged chunk")
            chunk_matrices.append(chunk_matrix)

        combined = np.concatenate(chunk_matrices, axis=0).astype(np.float32, copy=False)
        _validate_embedding_matrix(combined, expected_rows=len(ids), label=f"{column} final embeddings")
        target = output / f"text_embeddings_{column}.npy"
        temporary = target.with_name(target.stem + ".tmp.npy")
        np.save(temporary, combined)
        temporary.replace(target)
        outputs[column] = target
        del combined, chunk_matrices
        gc.collect()

    index = pd.DataFrame({"row_index": np.arange(len(ids)), "video_id": ids})
    write_csv_atomic(output / "text_embedding_index.csv", index)
    write_json_atomic(
        output / "text_embedding_metadata.json",
        {
            "model_id": MODEL_ID,
            "model_revision": revision,
            "inference_precision": "float32",
            "model_parameter_dtype": model_dtype,
            "saved_embedding_dtype": "float32",
            "embedding_dimension": EMBEDDING_DIMENSION,
            "num_queries": len(ids),
            "text_columns": list(columns),
            "batch_size": batch_size,
            "checkpoint_chunk_size": chunk_size,
            "max_length": max_length,
            "normalization": "L2 normalized by get_text_features(normalize=True)",
            "device": str(torch_device),
            "transformers_version": transformers.__version__,
            "pytorch_version": torch.__version__,
            "python_version": platform.python_version(),
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
        },
    )
    return outputs


def _read_video_frames_random_then_fallback(video_path: Path, num_frames: int):
    """Decode uniformly sampled frames, falling back to actual sequential frame count."""
    import cv2
    from PIL import Image

    _require_positive(num_frames=num_frames)
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"Cannot open video: {video_path}")
    reported_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if reported_count <= 0:
        capture.release()
        raise RuntimeError(f"Invalid reported frame count: {video_path}")

    targets = np.linspace(0, reported_count - 1, num_frames).astype(int)
    frames: list[Image.Image | None] = [None] * num_frames
    random_access_succeeded = True
    try:
        for position, frame_index in enumerate(targets):
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
            ok, frame = capture.read()
            if not ok or frame is None:
                random_access_succeeded = False
                break
            frames[position] = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    finally:
        capture.release()

    if random_access_succeeded and all(frame is not None for frame in frames):
        return frames, None

    counter = cv2.VideoCapture(str(video_path))
    if not counter.isOpened():
        counter.release()
        raise RuntimeError(f"Cannot reopen video for sequential fallback: {video_path}")
    actual_count = 0
    try:
        while True:
            ok, frame = counter.read()
            if not ok or frame is None:
                break
            actual_count += 1
    finally:
        counter.release()
    if actual_count <= 0:
        raise RuntimeError(f"No decodable frames: {video_path}")

    actual_targets = np.linspace(0, actual_count - 1, num_frames).astype(int)
    positions: dict[int, list[int]] = {}
    for output_position, frame_index in enumerate(actual_targets):
        positions.setdefault(int(frame_index), []).append(output_position)

    fallback_frames: list[Image.Image | None] = [None] * num_frames
    decoder = cv2.VideoCapture(str(video_path))
    if not decoder.isOpened():
        decoder.release()
        raise RuntimeError(f"Cannot reopen video for fallback sampling: {video_path}")
    current = 0
    try:
        while current <= int(actual_targets[-1]):
            ok, frame = decoder.read()
            if not ok or frame is None:
                break
            if current in positions:
                image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                for output_position in positions[current]:
                    fallback_frames[output_position] = image.copy()
            current += 1
    finally:
        decoder.release()

    if any(frame is None for frame in fallback_frames):
        raise RuntimeError(f"Sequential fallback could not recover every sampled frame: {video_path}")
    audit = {
        "video_id": video_path.stem,
        "reported_frame_count": reported_count,
        "actual_decodable_frame_count": actual_count,
        "difference": reported_count - actual_count,
        "sampled_frame_indices": json.dumps(actual_targets.tolist()),
        "sampling_method": "uniform_over_actual_decodable_frames",
    }
    return fallback_frames, audit


def extract_video_embeddings(
    video_index_csv: str | Path,
    video_dir: str | Path,
    output_dir: str | Path,
    *,
    revision: str = MODEL_REVISION,
    num_frames: int = 16,
    chunk_size: int = 25,
    image_size: int = 224,
    device: str | None = None,
) -> Path:
    """Extract one vector per video with audited decoding fallback and resumable chunks."""
    import torch
    import transformers

    _require_positive(num_frames=num_frames, chunk_size=chunk_size, image_size=image_size)
    index = read_csv(video_index_csv)
    if "video_id" not in index.columns or index["video_id"].isna().any():
        raise ValueError("Video index must contain nonmissing video_id values")
    ids = index["video_id"].astype(str).tolist()
    if any(not value.strip() for value in ids) or len(ids) != len(set(ids)):
        raise ValueError("Video index IDs must be nonempty and unique")

    video_root = Path(video_dir)
    paths = {path.stem: path for path in video_root.glob("*.mp4")}
    missing = [video_id for video_id in ids if video_id not in paths]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} MP4 files; first IDs: {missing[:10]}")
    ordered_paths = [paths[video_id] for video_id in ids]

    model, _, processor, torch_device = load_clipstral(
        revision,
        device=device,
        image_size=image_size,
    )
    model_dtype = next(model.parameters()).dtype
    output = Path(output_dir)
    checkpoint_dir = output / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    all_fallback_records: list[dict[str, object]] = []
    all_chunk_matrices: list[np.ndarray] = []

    for chunk_id, start in enumerate(range(0, len(ids), chunk_size)):
        end = min(start + chunk_size, len(ids))
        chunk_ids = ids[start:end]
        chunk_paths = ordered_paths[start:end]
        source_signature = _video_stat_signature(chunk_paths)
        checkpoint = checkpoint_dir / f"video_chunk_{chunk_id:04d}.npz"

        if checkpoint.exists():
            with np.load(checkpoint, allow_pickle=False) as saved:
                if int(saved["schema_version"].item()) != CHECKPOINT_SCHEMA_VERSION:
                    raise ValueError(f"Checkpoint schema mismatch; remove and regenerate: {checkpoint}")
                if saved["video_ids"].astype(str).tolist() != chunk_ids:
                    raise ValueError(f"Video checkpoint ID mismatch: {checkpoint}")
                if str(saved["revision"].item()) != revision:
                    raise ValueError(f"Video checkpoint revision mismatch: {checkpoint}")
                if int(saved["num_frames"].item()) != num_frames:
                    raise ValueError(f"Video checkpoint frame-count mismatch: {checkpoint}")
                if int(saved["image_size"].item()) != image_size:
                    raise ValueError(f"Video checkpoint image-size mismatch: {checkpoint}")
                if str(saved["source_signature"].item()) != source_signature:
                    raise ValueError(f"Video source fingerprint mismatch: {checkpoint}")
                matrix = saved["embeddings"].astype(np.float32)
                fallback_records = json.loads(str(saved["fallback_records_json"].item()))
            _validate_embedding_matrix(matrix, expected_rows=len(chunk_ids), label=f"Video checkpoint {checkpoint}")
            all_chunk_matrices.append(matrix)
            all_fallback_records.extend(fallback_records)
            continue

        chunk_vectors: list[np.ndarray] = []
        chunk_fallback_records: list[dict[str, object]] = []
        for video_id in chunk_ids:
            frames, fallback = _read_video_frames_random_then_fallback(paths[video_id], num_frames)
            if fallback is not None:
                chunk_fallback_records.append(fallback)

            processed = processor(frames, return_tensors="pt")
            pixels = processed["pixel_values"]
            if isinstance(pixels, list):
                tensors = [item if isinstance(item, torch.Tensor) else torch.as_tensor(item) for item in pixels]
                pixels = torch.stack(tensors)
            if not isinstance(pixels, torch.Tensor):
                pixels = torch.as_tensor(pixels)
            pixels = pixels.to(device=torch_device, dtype=model_dtype)
            if pixels.ndim != 4 or pixels.shape[0] != num_frames:
                raise ValueError(
                    f"{video_id}: expected ({num_frames}, C, H, W) processed frames, got {tuple(pixels.shape)}"
                )

            with torch.inference_mode():
                features = model.get_video_features([pixels])
            vector = features[0].detach().float().cpu().numpy().astype(np.float32, copy=False)
            if vector.shape != (EMBEDDING_DIMENSION,) or not np.isfinite(vector).all():
                raise ValueError(f"Invalid video feature for {video_id}: {vector.shape}")
            if not np.isclose(np.linalg.norm(vector), 1.0, atol=1e-3):
                raise ValueError(f"Video feature is not L2-normalized: {video_id}")
            chunk_vectors.append(vector)
            del processed, pixels, features

        chunk_matrix = np.stack(chunk_vectors).astype(np.float32, copy=False)
        _validate_embedding_matrix(chunk_matrix, expected_rows=len(chunk_ids), label=f"Video chunk {chunk_id}")
        _atomic_checkpoint(
            checkpoint,
            schema_version=np.asarray(CHECKPOINT_SCHEMA_VERSION),
            video_ids=np.asarray(chunk_ids, dtype=str),
            embeddings=chunk_matrix,
            revision=np.asarray(revision),
            num_frames=np.asarray(num_frames),
            image_size=np.asarray(image_size),
            source_signature=np.asarray(source_signature),
            fallback_records_json=np.asarray(json.dumps(chunk_fallback_records)),
        )
        all_chunk_matrices.append(chunk_matrix)
        all_fallback_records.extend(chunk_fallback_records)
        del chunk_matrix, chunk_vectors
        gc.collect()
        if torch_device.type == "cuda":
            torch.cuda.empty_cache()

    final_matrix = np.concatenate(all_chunk_matrices, axis=0).astype(np.float32, copy=False)
    _validate_embedding_matrix(final_matrix, expected_rows=len(ids), label="Final video embeddings")
    output.mkdir(parents=True, exist_ok=True)
    target = output / "video_embeddings.npy"
    temporary = target.with_name(target.stem + ".tmp.npy")
    np.save(temporary, final_matrix)
    temporary.replace(target)

    write_csv_atomic(
        output / "video_embedding_index.csv",
        pd.DataFrame({"row_index": np.arange(len(ids)), "video_id": ids}),
    )
    fallback_columns = [
        "video_id",
        "reported_frame_count",
        "actual_decodable_frame_count",
        "difference",
        "sampled_frame_indices",
        "sampling_method",
    ]
    write_csv_atomic(
        output / "video_sampling_fallback_audit.csv",
        pd.DataFrame(all_fallback_records, columns=fallback_columns),
    )
    write_json_atomic(
        output / "video_embedding_metadata.json",
        {
            "model_id": MODEL_ID,
            "model_revision": revision,
            "num_videos": len(ids),
            "num_frames_per_video": num_frames,
            "frame_sampling": "uniform sampling including first and last frame",
            "random_seeking": "primary",
            "sequential_decoding": "fallback; actual decodable frame count measured before uniform resampling",
            "image_processor_size": image_size,
            "embedding_dimensions": EMBEDDING_DIMENSION,
            "inference_precision": "float32",
            "saved_embedding_dtype": "float32",
            "model_parameter_dtype": str(model_dtype),
            "device": str(torch_device),
            "normalization": "L2-normalized model output",
            "checkpoint_chunk_size": chunk_size,
            "checkpoint_schema_version": CHECKPOINT_SCHEMA_VERSION,
            "video_source_fingerprint": "ordered file name, byte size, and mtime_ns (fast resume guard; not a content hash)",
            "fallback_count": len(all_fallback_records),
            "transformers_version": transformers.__version__,
            "pytorch_version": torch.__version__,
            "python_version": platform.python_version(),
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
        },
    )
    return target
