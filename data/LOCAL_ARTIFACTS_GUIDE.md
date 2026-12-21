# Local research artifacts

The complete local experiment bundle is delivered separately as `Arabic_Text_to_Video_Retrieval_Local_Artifacts.zip`.

## Install the bundle

From the repository root, extract the archive so that the files land under `data/local/`:

```bash
unzip Arabic_Text_to_Video_Retrieval_Local_Artifacts.zip -d .
```

Then verify the files and recorded outputs:

```bash
python scripts/verify_real_artifacts.py --data-dir data/local
pytest -q
```

## What is included

- The 1,003-row paragraph-level multilingual test subset and exact normalized model-input CSV.
- The controlled prefix-ablation input CSV.
- Four historical text embedding arrays and the historical video embedding array.
- Ordered text/video indexes and extraction/evaluation metadata.
- Video decoding fallback audit.
- Multilingual and controlled-prefix similarity matrices, query-level ranks, metric tables, bootstrap intervals, permutation tests, and diagnostic CSVs.

## What is not included

- Original MP4 video files.
- Model weights.
- The newly extracted paired Control/Treatment text embedding arrays (the saved Control/Treatment similarity matrices and evaluation results are included).

The `data/local/` directory is ignored by Git. Keep the artifact bundle private unless the redistribution terms for every underlying source and derived file have been checked. Do not force-add these files to a public repository by default.
