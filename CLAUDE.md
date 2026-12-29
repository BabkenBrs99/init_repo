# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Item recommendation pipeline: trains an implicit ALS model (via the `implicit` library) on user–item interactions and compares its MAP@10 against a random baseline. Dependencies are managed with Poetry (Python >=3.9, <3.13).

## Commands

```console
poetry install                         # install deps (incl. dev: black, flake8, pylint)
poetry run python run.py               # run the full pipeline
poetry run python run.py ials_params.n_iter=30 seed=0   # Hydra overrides of conf/config.yaml
poetry run black .                     # format (line length 88)
poetry run flake8 item_rec run.py
poetry run pylint item_rec run.py
```

`pyproject.toml` also contains a `[tool.ruff]` config (Google-style docstrings, isort with `item_rec` as first-party), but ruff is not in the dev dependencies. There is no test suite.

## Architecture

`run.py` is the single entry point (a `@hydra.main` function reading `conf/config.yaml`) and wires the stages in order:

1. `utils.load_data()` — downloads the CSVs from the Hugging Face dataset `KenBars/item_rec` into `./data/` only if files are missing. Paths are relative to the current working directory, so run from the repo root. Hydra writes run logs to `outputs/` (gitignored, as is `data/`).
2. `preprocess.PreprocessData.get_data()` — reads `interactions.csv` (columns `row`=user, `col`=item, `data`=value), pivots into a dense table and converts to a `scipy.sparse.csr_matrix`. Users/items are positional indices of the pivot, not raw IDs.
3. `PreprocessData.train_test_split()` — per-user split: ~80% of each user's items stay in train, the rest go to a `dict[user_idx -> item array]` test set, and test items are zeroed out of the train matrix (to prevent leakage). Users with a single interaction get it entirely in test.
4. `models.IALS` / `models.RandomModel` — both share a `fit(train_csr)` / `predict()` interface; `predict()` takes no args and returns a list (indexed by user) of top-`n_recs` item index arrays, excluding items already seen in train.
5. `metrics.Map10` — takes those recommendation lists plus the test dict and computes MAP@10 (AP normalized by `min(10, |relevant|)`).

Only `interactions.csv` is used by the pipeline; the other downloaded files (item price/asset/subclass, user age/region) are listed in config but currently unused. Several steps call `.toarray()` on the full interaction matrix, so memory scales with users × items.

`notebooks/experiments.ipynb` is optional exploratory work, not part of the pipeline.
