# Query-Form Sensitivity in Arabic Text-to-Video Retrieval

**Research code and reproducibility artifacts for comparing English, Modern Standard Arabic (MSA), Palestinian Arabic, and Arabizi queries with a fixed multimodal retrieval encoder.**

[![CI](https://github.com/SamehDheir/arabic-text-to-video-retrieval/actions/workflows/tests.yml/badge.svg)](https://github.com/SamehDheir/arabic-text-to-video-retrieval/actions/workflows/tests.yml)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Model](https://img.shields.io/badge/Encoder-Clipstral-6A5ACD)](https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B)

This repository contains the maintained Python implementation, the original Colab notebook, experiment configuration, tests, aggregate reference tables, and documentation for a study of **query-form sensitivity in paragraph-to-whole-video retrieval**. The pretrained encoder is evaluated in a zero-shot setting; it is not fine-tuned for this study.

> **Task scope.** The evaluation ranks complete video embeddings against paragraph-level text queries. It does **not** retrieve temporal intervals, localize moments, or report temporal IoU. This distinction matters because the source DiDeMo benchmark was originally designed for moment localization.

## At a glance

- **1,003** held-out test videos and one aligned paragraph query per video and language condition.
- **Four query forms:** English, MSA, Palestinian Arabic, and Arabizi.
- **One shared gallery:** the same 1,003 whole-video candidates are used for every query condition.
- **Encoder:** `mistralai/Mistral-Multimodal-Embed-1B` (Clipstral), with 1,024-dimensional embeddings.
- **Video representation:** 16 uniformly sampled frames per video.
- **Evaluation:** cosine similarity, Recall@1/5/10, MRR, conservative tie handling, paired bootstrap intervals, paired sign-flip tests, and Holm correction.
- **Additional intervention:** a controlled Arabizi prefix-joining ablation that changes only selected hyphenated prefix forms.

## Main recorded results

The table reports conservative `worst_rank` results, which are used for inferential comparisons. Values were recomputed from the supplied embedding arrays and matched the saved metrics.

| Query form | Recall@1 | Recall@5 | Recall@10 | MRR | Median worst rank |
|---|---:|---:|---:|---:|---:|
| English | 48.06% | 72.68% | 79.86% | 0.59153 | 2 |
| MSA | 34.20% | 59.62% | 68.69% | 0.46158 | 3 |
| Palestinian Arabic | 24.03% | 42.57% | 53.04% | 0.33311 | 9 |
| Arabizi | 3.39% | 6.08% | 8.37% | 0.05285 | 317 |

These results characterize this encoder, this processed subset, these particular text representations, and this video gallery. They must not be interpreted as a ranking of the linguistic value or quality of the languages or dialects.

### Pairwise statistical analysis

The maintained implementation recomputes six language pairs across four metrics (24 tests), using paired query-level bootstrap intervals and 10,000 sign-flip permutations per test, followed by Holm-Bonferroni correction. The recomputed results show 24/24 adjusted tests below 0.05. The permutation minimum at 10,000 samples is `1/10,001`; a p-value at this floor is a Monte Carlo resolution limit, not a probability of zero.

See:

- [`results/reference/retrieval_metrics.csv`](results/reference/retrieval_metrics.csv)
- [`results/reference/bootstrap_confidence_intervals.csv`](results/reference/bootstrap_confidence_intervals.csv)
- [`results/reference/multilingual_paired_permutation_holm_tests.csv`](results/reference/multilingual_paired_permutation_holm_tests.csv)
- [`results/reference/bootstrap_confidence_intervals.csv`](results/reference/bootstrap_confidence_intervals.csv)

## Controlled Arabizi prefix-joining ablation

The Control text was reconstructed from `arabizi_clean_paragraph` and exactly matched all **1,003/1,003** saved baseline Arabizi model inputs. The Treatment joined only the selected hyphenated prefix patterns `el-`, `w-`, `b-`, `l-`, and `3al-`. This changed 990 queries and covered 5,229 targeted prefix-hyphen occurrences.

| Metric | Control | Prefix-joined treatment | Treatment − control | Paired 95% CI for difference |
|---|---:|---:|---:|---:|
| Recall@1 | 3.3898% | 2.1934% | −1.1964 pp | [−1.9940, −0.4985] pp |
| Recall@5 | 6.0818% | 4.7856% | −1.2961 pp | [−2.1934, −0.4985] pp |
| Recall@10 | 8.3749% | 6.4806% | −1.8943 pp | [−2.8913, −0.8973] pp |
| MRR | 0.052685 | 0.039789 | −0.012896 | [−0.019048, −0.007346] |

The recorded run used 10,000 paired bootstrap resamples and 50,000 two-sided paired sign-flip permutations, with Holm correction across the four primary metrics. All four adjusted tests were below 0.05. This finding applies to the specified transformation, model, subset, and gallery; it does not show that every Arabizi normalization strategy is harmful.

See [`results/reference/controlled_prefix_metrics.csv`](results/reference/controlled_prefix_metrics.csv), [`controlled_prefix_bootstrap_ci.csv`](results/reference/controlled_prefix_bootstrap_ci.csv), and [`controlled_prefix_permutation_tests.csv`](results/reference/controlled_prefix_permutation_tests.csv).

## Repository structure

```text
.
├── .github/workflows/tests.yml       # Continuous integration
├── CITATION.cff                      # Citation metadata for the code repository
├── configs/experiment.json           # Recorded settings and historical caveats
├── data/
│   ├── README.md                     # Local artifact layout
│   └── LOCAL_ARTIFACTS_GUIDE.md      # How to install the separate private bundle
├── docs/
│   ├── DATA_CARD.md
│   ├── EXPERIMENT_PROTOCOL.md
│   ├── LICENSING.md
│   ├── REPRODUCIBILITY.md
│   └── GITHUB_RELEASE.md
├── notebooks/
│   └── original_experiment.ipynb     # 39-cell source workflow; saved outputs cleared
├── results/reference/                # Aggregate tables only
├── scripts/
│   ├── run_audit.py
│   ├── prepare_prefix_ablation.py
│   ├── evaluate_embeddings.py
│   └── verify_real_artifacts.py
├── src/arabic_t2v/                   # Maintained Python package and CLI
├── tests/                            # Unit and real-bundle integration tests
├── pyproject.toml
└── README.md
```

The full local experiment artifacts are placed under `data/local/` when supplied. This directory is intentionally ignored by Git; it is not part of a normal public Git commit. The project delivery archive includes a separate local-artifacts bundle so the real arrays and matrices can be verified locally. See [`data/README.md`](data/README.md).

## Quick start

### 1. Install the research package

Python 3.10 or newer is required.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\\Scripts\\activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

### 2. Run tests

```bash
pytest -q
```

The unit tests run on a CPU-only environment. Integration tests against the full local research bundle run automatically when `data/local/` is present; they are skipped in a clean public clone until the local artifacts have been placed there. In the supplied local workspace, the complete suite finished with **23 passed**.

### 3. Verify the supplied real artifacts

After extracting the local-artifacts archive into the repository root so that it creates `data/local/`, run:

```bash
python scripts/verify_real_artifacts.py --data-dir data/local
```

The verification performed on the supplied bundle passed **44/44 checks**. It validates identifiers and ordering, exact Arabizi normalization reconstruction, finite and normalized embedding arrays, similarity-matrix reproduction, and retrieval-metric reproduction. It also writes a SHA-256 manifest and a machine-readable verification report under `results/reference/`.

### 4. Audit the inputs

```bash
arabic-t2v audit \
  --paragraphs data/local/dataset/didemo_ar_test_paragraphs_multilingual.csv \
  --model-inputs data/local/dataset/model_input_texts.csv \
  --text-index data/local/indices/text_embedding_index.csv \
  --video-index data/local/indices/video_embedding_index.csv \
  --output-dir outputs/audit
```

### 5. Rebuild the controlled prefix-ablation inputs

```bash
arabic-t2v prepare-ablation \
  --source-csv data/local/dataset/didemo_ar_test_paragraphs_multilingual.csv \
  --baseline-csv data/local/dataset/model_input_texts.csv \
  --source-text-column arabizi_clean_paragraph \
  --baseline-text-column arabizi \
  --output-csv outputs/controlled_prefix_ablation_inputs.csv
```

This command is fail-closed: it stops if the reconstructed Control does not exactly equal all stored baseline Arabizi inputs.

## Recompute results without model weights

All commands in this section work from the supplied vectors or saved similarity matrices and do not download Clipstral weights.

### From saved embeddings

```bash
arabic-t2v evaluate \
  --text-embedding-dir data/local/embeddings \
  --video-embeddings data/local/embeddings/video_embeddings.npy \
  --paragraphs data/local/dataset/didemo_ar_test_paragraphs_multilingual.csv \
  --text-index data/local/indices/text_embedding_index.csv \
  --video-index data/local/indices/video_embedding_index.csv \
  --output-dir outputs/multilingual_recomputed \
  --bootstrap 10000 --permutations 10000 --seed 42
```

### From archived multilingual similarity matrices

```bash
arabic-t2v evaluate-matrices \
  --similarity-archive data/local/evaluation/multilingual/similarity_matrices.npz \
  --video-index data/local/indices/video_embedding_index.csv \
  --output-dir outputs/multilingual_from_matrices \
  --bootstrap 10000 --permutations 10000 --seed 42
```

### From archived controlled-ablation similarity matrices

```bash
arabic-t2v evaluate-matrices \
  --similarity-archive data/local/evaluation/controlled_prefix/controlled_similarity_matrices.npz \
  --video-index data/local/indices/video_embedding_index.csv \
  --output-dir outputs/controlled_prefix_recomputed \
  --prefix-mode \
  --bootstrap 10000 --permutations 50000 --seed 42
```

## Fresh embedding extraction

A compatible PyTorch build must be installed separately for the target CPU/CUDA environment. Use the [official PyTorch installation selector](https://pytorch.org/get-started/locally/), then install the model extra:

```bash
python -m pip install -e ".[dev]"
python -m pip install -r requirements-model.txt
```

The maintained extraction pipeline pins the model, tokenizer, and image processor to the same immutable snapshot:

```text
mistralai/Mistral-Multimodal-Embed-1B
bfdaf7bd6fd65a1c3c5cbb3cecf884ce153751ff
```

### Text embeddings

```bash
arabic-t2v extract-text \
  --input-csv data/local/dataset/model_input_texts.csv \
  --output-dir outputs/text_embeddings_pinned \
  --languages english msa palestinian arabizi \
  --revision bfdaf7bd6fd65a1c3c5cbb3cecf884ce153751ff \
  --batch-size 16 --chunk-size 80 --max-length 512
```

### Controlled prefix-ablation text embeddings

To freshly encode the paired Control and Treatment strings with the same pinned tokenizer/model settings:

```bash
arabic-t2v extract-text \
  --input-csv data/local/dataset/controlled_prefix_ablation_inputs.csv \
  --output-dir outputs/controlled_prefix_text_pinned \
  --languages arabizi_control prefix_joined_variant \
  --revision bfdaf7bd6fd65a1c3c5cbb3cecf884ce153751ff \
  --batch-size 16 --chunk-size 80 --max-length 512
```

### Video embeddings

The original MP4 files are not included in the repository package. Supply a local directory containing one file named `<video_id>.mp4` for every row in the video index:

```bash
arabic-t2v extract-video \
  --video-index data/local/indices/video_embedding_index.csv \
  --video-dir project-data/videos/test \
  --output-dir outputs/video_embeddings_pinned \
  --revision bfdaf7bd6fd65a1c3c5cbb3cecf884ce153751ff \
  --num-frames 16 --chunk-size 25 --image-size 224
```

The video pipeline attempts random frame seeking first. If any requested frame cannot be read, it counts the actually decodable frames sequentially and resamples uniformly over that count. The fallback is recorded in `video_sampling_fallback_audit.csv`. Both extraction pipelines use resumable checkpoints that validate ordered IDs, source signatures, model revision, and relevant extraction settings before reuse.

### Evaluate the newly extracted Control/Treatment pair

For a strict fresh ablation run, use the freshly extracted video gallery from the same pinned model revision as the Control/Treatment text vectors:

```bash
arabic-t2v evaluate-ablation \
  --control-embeddings outputs/controlled_prefix_text_pinned/text_embeddings_arabizi_control.npy \
  --treatment-embeddings outputs/controlled_prefix_text_pinned/text_embeddings_prefix_joined_variant.npy \
  --video-embeddings outputs/video_embeddings_pinned/video_embeddings.npy \
  --query-index outputs/controlled_prefix_text_pinned/text_embedding_index.csv \
  --video-index outputs/video_embeddings_pinned/video_embedding_index.csv \
  --output-dir outputs/controlled_prefix_pinned \
  --bootstrap 10000 --permutations 50000 --seed 42
```

This is a new fully pinned run. Its values may differ from the historical controlled result because the historical video embedding revision was not recorded.

### Tokenizer diagnostics

```bash
arabic-t2v tokenization \
  --model-inputs data/local/dataset/model_input_texts.csv \
  --ranks data/local/evaluation/multilingual/per_query_retrieval_ranks.csv \
  --output-dir outputs/tokenization \
  --revision bfdaf7bd6fd65a1c3c5cbb3cecf884ce153751ff
```

## Reproducibility notes and limitations

1. **Historical model revision:** the original multilingual text-embedding metadata has `model_revision: null`. The historical video metadata does not include an immutable revision either. Exact historical text/video snapshot identity cannot be established from the supplied records.
2. **Historical inference precision:** the original text metadata reports `float16 inference`, while the saved arrays are float32. The original multilingual text-extraction cell is not present in the supplied 39-cell notebook, so the recorded inference precision cannot be independently verified from that notebook. Saved vector dtype does not prove inference precision.
3. **Controlled-ablation vectors:** the archived Control/Treatment similarity matrices and ranking outputs are supplied, but the paired Control/Treatment text embedding `.npy` vectors are not. The saved ranking results can be re-evaluated from the matrices; producing new vectors requires the pinned extraction command.
4. **Historical vs controlled Control:** the newly extracted Control vectors were very close to, but not bit-identical with, the historical Arabizi vectors (mean row-wise cosine similarity approximately 0.999999285). The controlled paired experiment uses the newly extracted Control and Treatment, not a substitution of the historical vector array.
5. **Linguistic provenance:** the current artifact records do not establish a complete reviewer protocol, annotator count, adjudication procedure, or inter-annotator agreement for all 1,003 query representations. Do not claim full-sample human validation without separate primary documentation.
6. **One encoder and one subset:** the multilingual comparison describes one pretrained encoder on one 1,003-video test subset. It does not establish the same ranking for all models, datasets, dialects, or Arabizi conventions.
7. **Whole-video ranking:** findings concern paragraph-to-whole-video retrieval, not temporal moment localization.
8. **Video sampling:** 16 frames were used per video. Sequential fallback was required for 43 videos in the historical extraction. The same archived video gallery was used across query forms.
9. **Third-party code:** model loading uses `trust_remote_code=True`. Inspect upstream model code and retain the pinned revision when running extraction.

See [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md), [`docs/DATA_CARD.md`](docs/DATA_CARD.md), and [`docs/LICENSING.md`](docs/LICENSING.md) before making public release or publication claims.

## Data, copyright, and licensing

`data/local/` is excluded from Git by default. The local bundle contains source-derived paragraph text, model inputs, embedding arrays, indexes, metadata, and evaluation artifacts. It is supplied separately for local verification; it must not be redistributed publicly until the applicable DiDeMo, DiDeMo-AR/AutoArabic, and media terms have been checked. No MP4 files or model weight files are included.

No code license has been assigned to this repository yet. Until a `LICENSE` file is added, the code should be treated as all rights reserved. A future code license will apply only to original project code and documentation, not third-party data, media, captions, embeddings derived from those assets, or model weights. See [`docs/LICENSING.md`](docs/LICENSING.md).

## Citation

Citation metadata is provided in [`CITATION.cff`](CITATION.cff). For the underlying resources and encoder, cite DiDeMo, AutoArabic/DiDeMo-AR, and Clipstral as listed in [`docs/EXPERIMENT_PROTOCOL.md`](docs/EXPERIMENT_PROTOCOL.md). Replace the working manuscript citation with a DOI or stable public URL once the manuscript is formally released.

## Maintainer

**Sameh Dheir** — research code and experiment maintenance.

Please use GitHub Issues for bug reports, reproducibility questions, and proposed improvements after the repository is published.
