# Experiment Protocol

## A. Multilingual query-form evaluation

1. Load the processed one-row-per-video paragraph CSV and model input CSV.
2. Validate exact `video_id` order against paragraph, text-index, and video-index files.
3. Load one 1,024-dimensional text embedding per query for each of four conditions: English, MSA, Palestinian Arabic, and Arabizi.
4. Load the shared 1,024-dimensional video embedding matrix.
5. Confirm all arrays are finite and L2-normalized.
6. Compute cosine similarity as a matrix product `text_embeddings @ video_embeddings.T`.
7. Treat the diagonal as the ground-truth pairing after explicit ordered-ID equality checks.
8. For each query, compute best rank as the count of candidates with strictly larger similarity plus one; compute worst rank as the count of candidates with greater-than-or-equal similarity.
9. Report Recall@1/5/10, median and mean rank, and MRR. Use worst-rank metrics for conservative inference.
10. Compute paired query-level bootstrap confidence intervals and paired sign-flip permutation tests for all six language pairs and four metrics. Apply Holm-Bonferroni correction across the 24 tests.

## B. Tokenization and Arabizi diagnostics

Tokenization diagnostics use the Clipstral tokenizer with special tokens disabled and no truncation for measurement. Per-query measures include word count, subword-token count, subwords per word, character counts, and digit-related features. Rank-feature associations are descriptive Spearman correlations; non-significance does not prove the absence of an effect.

Arabizi marker inventories are descriptive. Do not automatically collapse spelling variants unless a documented linguistic normalization policy and human review support that choice.

## C. Controlled prefix ablation

1. Reconstruct Control from the raw `arabizi_clean_paragraph` using the documented baseline normalization.
2. Require exact row-wise equality with the stored `model_input_texts.csv` Arabizi column; stop on any mismatch.
3. Generate Treatment by joining only the configured prefix-hyphen forms: `el-`, `w-`, `b-`, `l-`, and `3al-`.
4. Extract Control and Treatment embeddings in the same session with the same tokenizer, model revision, dtype, maximum length, batch size, and normalization.
5. Evaluate both against the same fixed video gallery and the same ordered video IDs.
6. Compare per-query worst ranks and metrics using paired bootstrap confidence intervals and paired sign-flip permutation tests, with Holm correction across four primary metrics.

The provided controlled evaluation matrices and outputs correspond to a 1,003-query run with 10,000 paired bootstrap resamples and 50,000 sign-flip permutations. The newly generated paired Control/Treatment embedding arrays were not included in the supplied data archive.

## D. Video representation

The archived video experiment used 16 uniform frame positions including the first and last frames. Random frame seeking was attempted first. When random seeking failed, sequential decoding was used to count actual decodable frames and sample uniformly over that count. Fallback cases were recorded in a CSV audit.

## E. Model and software

- Model: `mistralai/Mistral-Multimodal-Embed-1B` (Clipstral).
- Pinned revision for fresh runs: `bfdaf7bd6fd65a1c3c5cbb3cecf884ce153751ff`.
- Fresh extraction uses float32 parameters/inference, L2-normalized outputs, and 1,024-dimensional embeddings.
- Video processor size in the archived extraction: 224.
- Text extraction batch size: 16; max length: 512; checkpoint chunk size: 80 for text.
- Video checkpoint chunk size: 25.

## Scope restriction

The study evaluates paragraph-to-whole-video ranking. It does not perform temporal moment localization and does not fine-tune Clipstral.

## References

- Hendricks, L. A., et al. (2017). *Localizing Moments in Video with Natural Language*. ICCV.
- Eltahir, M., et al. (2025). *AutoArabic: A Three-Stage Framework for Localizing Video-Text Retrieval Benchmarks*. ArabicNLP 2025.
- Tomasini, U., et al. (2026). *Clipstral: Image, Video, and Multilingual Text Embedder*. arXiv:2611.40240.
