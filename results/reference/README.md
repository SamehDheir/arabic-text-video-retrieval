# Reference result tables

These compact CSV files are public-facing aggregate results derived from the supplied local experiment artifacts. Query-level records, source captions, embedding arrays, and full similarity matrices remain in the local bundle and are excluded from public Git by default.

| File | Contents |
|---|---|
| `retrieval_metrics.csv` | Main multilingual retrieval metrics, including conservative worst-rank values |
| `bootstrap_confidence_intervals.csv` | Main per-language 95% paired-query bootstrap intervals |
| `multilingual_paired_permutation_holm_tests.csv` | Recomputed 24 pairwise language/metric tests from the saved per-query ranks (10,000 sign flips per test; Holm correction) |
| `tokenization_language_summary.csv` | Aggregate tokenizer fragmentation statistics |
| `controlled_prefix_metrics.csv` | Control and prefix-joined treatment retrieval metrics |
| `controlled_prefix_bootstrap_ci.csv` | Paired bootstrap confidence intervals for the prefix intervention |
| `controlled_prefix_permutation_tests.csv` | Four paired sign-flip tests with Holm correction (50,000 permutations) |
| `controlled_prefix_success_transitions.csv` | Query success transitions at Recall@1/5/10 |
| `real_artifact_verification.json` | Result of the real-artifact verification script |
| `local_artifact_sha256.csv` | SHA-256 manifest for the local artifact bundle; path entries are relative to `data/local/` |

The pairwise multilingual tests are recomputed from `per_query_retrieval_ranks.csv` using the maintained implementation. Pairwise 95% bootstrap intervals are included in the same table. With 10,000 permutations, the minimum attainable Monte Carlo p-value is `1/(10,001)`; a reported value at this floor is not an exact p-value of zero.
