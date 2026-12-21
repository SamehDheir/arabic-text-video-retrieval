# GitHub release checklist

## Before the first public push

- [ ] Review the README and confirm the repository URL and citation metadata.
- [ ] Choose and add a license for original code, if reuse permissions are intended. Do not assume that this license covers third-party datasets, videos, captions, embeddings, or model weights.
- [ ] Keep `data/local/`, source videos, model weights, checkpoints, and private outputs out of the public Git history.
- [ ] Confirm that any aggregate tables selected for the public repository are permissible to share.
- [ ] Check `git status --short` and `git check-ignore -v data/local/dataset/didemo_ar_test_paragraphs_multilingual.csv` before staging.
- [ ] Run `pytest -q` and `python scripts/verify_real_artifacts.py --data-dir data/local` locally.
- [ ] Replace the working manuscript citation with a DOI or stable public record after publication.

## Suggested repository metadata

- **Repository:** `arabic-text-to-video-retrieval`
- **Description:** Research code for evaluating query-form sensitivity in text-to-video retrieval across English, MSA, Palestinian Arabic, and Arabizi, including controlled Arabizi prefix ablation and statistical analysis.
- **Suggested topics:** `text-to-video-retrieval`, `multimodal-learning`, `arabic-nlp`, `arabizi`, `palestinian-arabic`, `vision-language-models`, `clipstral`, `information-retrieval`.

## First push

```bash
git init
git branch -M main
git add .
git status --short
# Confirm that data/local/ and all large/private artifacts are absent from the staged list.
git commit -m "Prepare reproducible Arabic text-to-video retrieval research code"
git remote add origin https://github.com/<YOUR_USERNAME>/arabic-text-to-video-retrieval.git
git push -u origin main
```

The `.gitignore` excludes local research data and generated outputs. Never use `git add -f` for those paths unless all redistribution permissions have been explicitly confirmed.
