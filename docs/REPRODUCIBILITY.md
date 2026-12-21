# Reproducibility statement and known gaps

## Verification against the supplied local artifacts

The following checks were run against the real files in `data/local/`:

- Paragraph table, model-input table, text index, video index, and controlled-ablation input contain the same ordered 1,003 `video_id` values.
- The documented Arabizi normalization reconstructs all 1,003 saved baseline Arabizi model inputs exactly.
- The controlled Control strings exactly match the original Arabizi model inputs; the Treatment differs for 990 queries and targets 5,229 selected prefix-hyphen occurrences.
- The four historical text arrays and historical video array each have shape `(1003, 1024)`, contain finite values, and have row-wise L2 norms approximately equal to one.
- Recomputed multilingual similarity matrices match the supplied matrices exactly at the stored float32 precision (maximum absolute difference: 0 for each language in the verification run).
- Recomputed Recall@1/5/10 and MRR values match the saved metrics for all four language conditions.
- The archived controlled Control/Treatment similarity matrices reproduce all eight stored Control/Treatment metric values.
- The verification script completed **44/44 checks successfully** for the supplied artifact bundle.

Run the verification from the repository root:

```bash
python scripts/verify_real_artifacts.py --data-dir data/local
```

This writes a machine-readable report and a SHA-256 manifest under `results/reference/`. Hashes in the manifest are calculated over every file under the local data directory at verification time.

## Historical model metadata limitations

1. The historical multilingual text metadata has `model_revision: null` and reports `float16 inference`. The corresponding original multilingual text-extraction cell is not present in the supplied 39-cell Colab notebook, so the recorded inference precision cannot be independently confirmed from that notebook. The saved embedding array dtype (`float32`) does not establish inference precision.
2. Historical video metadata records `torch.float32` model parameters but does not record an immutable model revision. Exact historical text/video snapshot identity cannot therefore be established.
3. The controlled-ablation text vectors were extracted in the same session using the pinned snapshot `bfdaf7bd6fd65a1c3c5cbb3cecf884ce153751ff` and float32 inference. The supplied archive contains the Control/Treatment similarity matrices and final ranking/statistical outputs, but not the paired Control/Treatment text embedding `.npy` arrays.
4. A comparison between the newly extracted Control vectors and the historical Arabizi vectors found mean row-wise cosine similarity of approximately `0.999999285`; the arrays were not bit-identical. The paired controlled ablation uses the newly extracted Control and Treatment outputs, not a substitution of the historical vector array.

## Scope limitations

- The multilingual comparison evaluates one pretrained encoder on one 1,003-video test subset.
- It uses one paragraph-level query per video and ranks whole-video embeddings. It does not evaluate temporal moment localization or temporal overlap.
- The study does not fine-tune Clipstral.
- The prefix intervention only joins the selected `el-`, `w-`, `b-`, `l-`, and `3al-` patterns. Its result should not be generalized to all transliteration or normalization strategies.
- The available research records do not establish a complete human linguistic-review protocol, annotator count, adjudication procedure, or inter-annotator agreement for all 1,003 query representations. Do not claim full-sample human validation unless separate primary documentation supports it.
- The video representation uses 16 sampled frames. Sequential fallback was required for 43 videos in the historical extraction; all 1,003 videos remained in the gallery.

## Fresh rerun protocol

For a fully pinned end-to-end rerun:

1. Re-extract all four language text embeddings using the pinned revision and float32 inference.
2. Re-extract the video embeddings from the exact source videos using the same pinned revision, float32 inference, and the recorded 16-frame / 224-pixel processor settings.
3. Re-run multilingual retrieval and statistical tests from the fresh embeddings.
4. Re-extract Control and Treatment together in one session, using the same tokenizer and model settings, and evaluate against the freshly extracted video gallery.
5. Compare the fresh run with the historical outputs and describe any differences transparently.
6. Record Python, PyTorch, Transformers, CUDA, driver, and accelerator versions, plus SHA-256 hashes of source files and outputs.

The maintained extractor uses resumable checkpoints. Text checkpoints validate model revision, ordered IDs, input-text signature, maximum length, and batch size. Video checkpoints validate model revision, ordered IDs, frame count, processor image size, and a fast ordered source fingerprint based on file names, byte sizes, and modification times. The video fingerprint is a resume guard, not a cryptographic content hash; maintain a separate SHA-256 manifest when stronger provenance is required.

## Interpretation

The recorded results characterize the specified encoder, processed test subset, text representations, and video gallery. They do not establish a universal performance order across models, datasets, Arabic dialects, or Arabizi conventions.
