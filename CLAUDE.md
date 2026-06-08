# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repo is (and the fork's purpose)

Upstream is the benchmark from Praski/Adamczyk/Czech, *"Benchmarking Pretrained
Molecular Embedding Models"* (arXiv:2508.06199): given a molecular dataset, embed
its SMILES with many pretrained models, then train/evaluate supervised heads.

This is a **fork** used for one narrow job: generate **CLAMP embeddings for a
custom drug set** (Tahoe-100M drugs) and export them in a form the sibling
project `../diffusion-scratch` consumes. The standing goal is to **extend the
embedding-generation path to models other than CLAMP, keeping the same export
processing.**

Git history shows exactly what is fork-original vs inherited:
- `31779f1` = upstream lightweight branch (benchmarking only, no models).
- `1b9e673` = vendored all `model_wrappers/*` from upstream.
- `3a2cb47` = the fork's own work: `custom_solver` in `src/common/data_v2.py`,
  `config/dataset/clf_tahoe100M.yaml`, the working CLAMP wrapper, and the
  `fixup.ipynb` "WM stuff" cells that export embeddings to a `.npz`.

When extending, prefer touching only this custom/Tahoe path; the rest is upstream
benchmark code kept for reference.

## Two-tier Python environments (read this first)

There are **two separate Python worlds**, and conflating them is the most common
mistake:

1. **Top-level / `bmm`** — the orchestration + data-prep + notebook code (`embed.py`,
   `download.py`, `score.py`, `fixup.ipynb`, `src/`). Run these with the mamba env
   `bmm` (Python 3.11). There is no `python` on PATH otherwise.
   - `mamba run -n bmm python <script>` / `mamba run -n bmm pip install ...`
   - `bmm` currently has only Python 3.11; install top-level deps with
     `mamba run -n bmm ./install_deps.sh` (reads `requirements.txt`).
2. **Per-model wrapper venvs** — each `model_wrappers/<m>/` gets its **own pyenv
   venv** (pinned by its `.python-version`, deps from its `init.sh`/`requirements.txt`).
   This isolation exists because the vendored models have mutually incompatible
   deps. `embed.py` actually runs *inside the wrapper's venv*, not `bmm` —
   `embed_wrapper.sh` creates/activates the venv, sources `init.sh`, then invokes
   `python embed.py`. Never run `embed.py` directly (it says so at the top).

## Core commands

```sh
# Embed a model over the configured dataset(s). First run builds the wrapper's
# pyenv venv + installs its deps. Output -> data/embedded/<dataset>/<Name>.joblib
./embed_wrapper.sh model_wrappers/clamp
./run_embed.sh clamp            # same, backgrounded, logs to logs_embed/

./embed_wrapper.sh -r model_wrappers/clamp   # -r reinstall venv, -d delete venv,
./embed_wrapper.sh --no-cache model_wrappers/clamp   # --no-cache recompute

# Prepare a dataset (.tab/TDC/OGB -> data/prepared/<name>.joblib). bmm + deps.
mamba run -n bmm python download.py

# Train/eval supervised heads -> data/meta.db (upstream benchmark path)
mamba run -n bmm python score.py --multirun +experiment=clamp
./run_scoring.sh clamp          # backgrounded
```

The dataset(s) a run targets are set in `config/embed.yaml` (`defaults: dataset:`
or the commented `hydra.sweeper.params +dataset: glob(...)` lines), currently
pinned to `clf_tahoe100M`.

## Embedding pipeline data flow

```
data/raw/<name>.tab            # TSV: Drug_ID, Drug(=SMILES), Y(=row index)
   │  download.py -> src/common/data_v2.py:load() picks a solver by
   │  dataset cfg source.name {TDC|OGB|custom}; custom_solver reads the .tab
   ▼
data/prepared/<name>.joblib    # Dataset (src/common/types.py); SMILES canonicalized
   │  embed_wrapper.sh -> embed.py: model_wrappers/<m>/wrapper.py:get_embedder(name)
   │  returns a SmilesEmbedder/GraphEmbedder; .embed() -> ndarray (N, D)
   ▼
data/embedded/<dataset>/<Name>.joblib   # EmbeddedDataset(X, y, splits, ...)
```

Key contracts (`src/common/types.py`, `docs/custom_model.md`):
- A wrapper subclasses `SmilesEmbedder` (gets `data["smiles"]`) or `GraphEmbedder`
  (gets `data["graph"]`), implements `forward()` -> `(N, D)` ndarray, and a `name`
  property. **`name` is the output filename** (`CLAMP` -> `CLAMP.joblib`) and must
  match the experiment config's `model_name`.
- `get_embedder(name, task=..., **kwargs)` must accept `**kwargs` — it's called with
  extra Hydra params. Failed rows should be returned as `np.nan`-filled vectors;
  `EmbeddedDataset.remove_failed_embeddings()` drops them (aborts if more than
  `max_invalid_embeddings`, default 50).
- Serialization is joblib on Python >=3.9, else a custom base64-JSON
  (`serialize_legacy`) — older wrapper venvs can't share pandas/pickle formats.

## Hydra config composition

- `config/embed.yaml` / `score.yaml` are the entry configs; they compose
  `embedding/default.yaml` (all the `data/*` dir paths) + a `dataset/*` + an
  experiment.
- `config/experiment/<m>.yaml` (selected via `+experiment=<m>`, set by each
  wrapper's `init.sh` as `HYDRA_EXPERIMENT`) provides `model_name`, joblib launcher
  + `n_jobs` for parallel multirun. May pull in `config/model/<m>_*.yaml` variants.
- `config/dataset/<name>.yaml` sets `task`, `metric`, and `source` (which solver
  in `data_v2.py` runs). `source.name: custom` is the fork's Tahoe path.

## The fork's export to `../diffusion-scratch` (the actual goal)

`fixup.ipynb` → "WM stuff" section is the end-to-end Tahoe pipeline; the cells:
1. Pull Tahoe-100M `drug_metadata` via HuggingFace `datasets` and write
   `data/raw/tahoe100M.tab` (`Drug_ID`=drug name, `Drug`=`canonical_smiles`, `Y`=index).
2. (then run the embed pipeline above to get `data/embedded/tahoe100M/CLAMP.joblib`)
3. Load that `EmbeddedDataset`, align `X` to the raw drugs by `Y`, reindex by drug
   name (`index.name = "drug"` to match diffusion-scratch's `obs_key`), and
   `np.savez(data/embedded/tahoe100M/clamp_embeddings.npz, **{drug: vector})`.

That `.npz` (a dict {drug_name: embedding}) is the artifact diffusion-scratch reads.
**To add a non-CLAMP model:** add `model_wrappers/<m>/` (`wrapper.py`,
`.python-version`, `init.sh`, deps) + `config/experiment/<m>.yaml`, run
`./embed_wrapper.sh model_wrappers/<m>`, then re-run the export step parametrized to
that model's `<Name>.joblib` instead of `CLAMP.joblib`.

## Notes / gotchas

- `data/`, `multirun/`, `outputs/`, model weights, and per-wrapper `venv/` are
  gitignored; results DBs/CSVs under `results/` are the exception that is tracked.
- `config/illegal_smiles.txt` is filtered out at embed time (some models choke on
  certain SMILES); reproduce the list via `selfies_debugger.ipynb`.
- `embed_wrapper.sh --clock` references a `clock.py` that does not exist in root —
  only `--embed` (default) works.
- Scoring threads: `n_jobs` in the experiment config × scikit-learn `n_jobs=32` in
  `src/eval/supervised/const.py`; large datasets use `memory_weight` to scale down.
