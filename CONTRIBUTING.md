# Contributing

Contributions that improve correctness, documentation, portability, and reproducibility are welcome.

## Development setup

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

## Before opening a pull request

1. Run `pytest -q`.
2. Run `ruff check .` if Ruff is installed.
3. Keep experiment settings explicit and record any change that affects preprocessing, model revision, precision, sampling, metrics, or statistical tests.
4. Never commit local research data, videos, model weights, embeddings, checkpoints, credentials, or private outputs.
5. Do not silently overwrite historical result files. Write new runs to a separate output directory and preserve their metadata.

## Research integrity

Changes that affect reported results must include a reproducible explanation and tests. Distinguish historical artifacts from fresh reruns, and do not present whole-video ranking as temporal moment localization.
