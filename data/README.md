# Local research data

The directory `data/local/` is intentionally excluded from Git through `.gitignore`. The delivered private data bundle contains the actual study artifacts required to audit the recorded experiment and recompute retrieval results locally.

Expected local layout:

```text
data/local/
├── dataset/
│   ├── didemo_ar_test_paragraphs_multilingual.csv
│   ├── model_input_texts.csv
│   └── controlled_prefix_ablation_inputs.csv
├── embeddings/
│   ├── text_embeddings_english.npy
│   ├── text_embeddings_msa.npy
│   ├── text_embeddings_palestinian.npy
│   ├── text_embeddings_arabizi.npy
│   └── video_embeddings.npy
├── indices/
│   ├── text_embedding_index.csv
│   └── video_embedding_index.csv
├── metadata/
│   ├── text_embedding_metadata.json
│   ├── video_embedding_metadata.json
│   └── retrieval_metadata.json
├── video_audit/
│   └── video_sampling_fallback_audit.csv
└── evaluation/
    ├── multilingual/
    └── controlled_prefix/
```

The local bundle supplied to the project includes the original 1,003-row test paragraph subset, the exact text inputs, the five historical embedding matrices, ordered indexes, metadata, a video-decoding fallback audit, multilingual retrieval outputs, and controlled-prefix similarity matrices and outputs.

The controlled-prefix similarity matrices are included; the paired Control/Treatment embedding vectors are not present in the supplied archive. Therefore, the recorded ranking results can be recomputed from the matrices, while the text-embedding extraction step must be rerun from the controlled input file to regenerate those vectors.

## Data handling

- Keep `data/local/` out of public Git commits unless redistribution rights for every source and derived artifact have been checked.
- Do not add original MP4 files or model weight files to the repository.
- Use the public source dataset's official download and access instructions where possible.
- Preserve the supplied CSVs and embeddings unchanged; write regenerated outputs to `outputs/`.
- Do not treat the code license (once selected) as a license for third-party data, captions, video content, or model files.
