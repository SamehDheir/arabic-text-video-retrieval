"""Command-line interface for the reproducible research pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import LANGUAGES, MODEL_REVISION
from .audit import audit_inputs
from .evaluation import evaluate_controlled_ablation_embeddings, evaluate_embeddings, evaluate_similarity_archive
from .extraction import extract_text_embeddings, extract_video_embeddings
from .normalization import prepare_controlled_prefix_ablation
from .tokenization import analyze_tokenization


def _print(value) -> None:
    print(json.dumps(value, indent=2, ensure_ascii=False, default=str))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="arabic-t2v", description="Arabic query-form sensitivity in text-to-video retrieval")
    sub = parser.add_subparsers(dest="command", required=True)

    audit = sub.add_parser("audit", help="Audit paragraph, model-input, and ID-index CSVs")
    audit.add_argument("--paragraphs", required=True)
    audit.add_argument("--model-inputs")
    audit.add_argument("--text-index")
    audit.add_argument("--video-index")
    audit.add_argument("--output-dir", required=True)

    prepare = sub.add_parser("prepare-ablation", help="Rebuild the strict Control/Treatment input CSV")
    prepare.add_argument("--source-csv", required=True)
    prepare.add_argument("--baseline-csv", required=True)
    prepare.add_argument("--output-csv", required=True)
    prepare.add_argument("--source-text-column", default="arabizi_clean_paragraph")
    prepare.add_argument("--baseline-text-column", default="arabizi")

    text = sub.add_parser("extract-text", help="Extract four-language Clipstral text embeddings (GPU recommended)")
    text.add_argument("--input-csv", required=True)
    text.add_argument("--output-dir", required=True)
    text.add_argument("--languages", nargs="+", default=list(LANGUAGES))
    text.add_argument("--revision", default=MODEL_REVISION)
    text.add_argument("--batch-size", type=int, default=16)
    text.add_argument("--chunk-size", type=int, default=80)
    text.add_argument("--max-length", type=int, default=512)
    text.add_argument("--device")

    video = sub.add_parser("extract-video", help="Extract 16-frame Clipstral video embeddings (GPU recommended)")
    video.add_argument("--video-index", required=True)
    video.add_argument("--video-dir", required=True)
    video.add_argument("--output-dir", required=True)
    video.add_argument("--revision", default=MODEL_REVISION)
    video.add_argument("--num-frames", type=int, default=16)
    video.add_argument("--chunk-size", type=int, default=25)
    video.add_argument("--image-size", type=int, default=224)
    video.add_argument("--device")

    evaluate = sub.add_parser("evaluate", help="Evaluate language embeddings against a shared video gallery")
    evaluate.add_argument("--text-embedding-dir", required=True)
    evaluate.add_argument("--video-embeddings", required=True)
    evaluate.add_argument("--paragraphs", required=True)
    evaluate.add_argument("--text-index", required=True)
    evaluate.add_argument("--video-index", required=True)
    evaluate.add_argument("--output-dir", required=True)
    evaluate.add_argument("--bootstrap", type=int, default=10_000)
    evaluate.add_argument("--permutations", type=int, default=10_000)
    evaluate.add_argument("--seed", type=int, default=42)

    ablation = sub.add_parser("evaluate-ablation", help="Evaluate paired Control/Treatment text embeddings against a shared video gallery")
    ablation.add_argument("--control-embeddings", required=True)
    ablation.add_argument("--treatment-embeddings", required=True)
    ablation.add_argument("--video-embeddings", required=True)
    ablation.add_argument("--query-index", required=True)
    ablation.add_argument("--video-index", required=True)
    ablation.add_argument("--output-dir", required=True)
    ablation.add_argument("--bootstrap", type=int, default=10_000)
    ablation.add_argument("--permutations", type=int, default=50_000)
    ablation.add_argument("--seed", type=int, default=42)

    matrices = sub.add_parser("evaluate-matrices", help="Recompute metrics from archived similarity matrices; no model required")
    matrices.add_argument("--similarity-archive", required=True)
    matrices.add_argument("--video-index", required=True)
    matrices.add_argument("--output-dir", required=True)
    matrices.add_argument("--prefix-mode", action="store_true")
    matrices.add_argument("--bootstrap", type=int, default=10_000)
    matrices.add_argument("--permutations", type=int, default=50_000)
    matrices.add_argument("--seed", type=int, default=42)

    token = sub.add_parser("tokenization", help="Generate tokenizer fragmentation diagnostics")
    token.add_argument("--model-inputs", required=True)
    token.add_argument("--ranks", required=True)
    token.add_argument("--output-dir", required=True)
    token.add_argument("--revision", default=MODEL_REVISION)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "audit":
        report = audit_inputs(
            args.paragraphs,
            model_input_csv=args.model_inputs,
            text_index_csv=args.text_index,
            video_index_csv=args.video_index,
            output_dir=args.output_dir,
        )
        _print(report)
        return 0 if report["passed"] else 2
    if args.command == "prepare-ablation":
        _print(prepare_controlled_prefix_ablation(
            args.source_csv, args.baseline_csv, args.output_csv,
            source_text_column=args.source_text_column,
            baseline_text_column=args.baseline_text_column,
        ))
        return 0
    if args.command == "extract-text":
        _print(extract_text_embeddings(
            args.input_csv, args.output_dir, text_columns=args.languages,
            revision=args.revision, batch_size=args.batch_size,
            chunk_size=args.chunk_size, max_length=args.max_length,
            device=args.device,
        ))
        return 0
    if args.command == "extract-video":
        _print({"video_embeddings": extract_video_embeddings(
            args.video_index, args.video_dir, args.output_dir,
            revision=args.revision, num_frames=args.num_frames,
            chunk_size=args.chunk_size, image_size=args.image_size,
            device=args.device,
        )})
        return 0
    if args.command == "evaluate":
        _print(evaluate_embeddings(
            text_embedding_dir=args.text_embedding_dir,
            video_embeddings_file=args.video_embeddings,
            paragraph_csv=args.paragraphs,
            text_index_csv=args.text_index,
            video_index_csv=args.video_index,
            output_dir=args.output_dir,
            n_bootstrap=args.bootstrap,
            n_permutations=args.permutations,
            seed=args.seed,
        ))
        return 0
    if args.command == "evaluate-ablation":
        _print(evaluate_controlled_ablation_embeddings(
            control_embeddings_file=args.control_embeddings,
            treatment_embeddings_file=args.treatment_embeddings,
            video_embeddings_file=args.video_embeddings,
            query_index_csv=args.query_index,
            video_index_csv=args.video_index,
            output_dir=args.output_dir,
            n_bootstrap=args.bootstrap,
            n_permutations=args.permutations,
            seed=args.seed,
        ))
        return 0
    if args.command == "evaluate-matrices":
        _print(evaluate_similarity_archive(
            args.similarity_archive, args.video_index, args.output_dir,
            prefix_mode=args.prefix_mode,
            n_bootstrap=args.bootstrap,
            n_permutations=args.permutations,
            seed=args.seed,
        ))
        return 0
    if args.command == "tokenization":
        _print(analyze_tokenization(args.model_inputs, args.ranks, args.output_dir, revision=args.revision))
        return 0
    raise AssertionError(f"Unhandled command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
