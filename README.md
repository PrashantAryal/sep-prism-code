# SEP-PRISM: interpretable raw time-series SEP forecasting

This folder contains the cleaned, reproducible code used for the final SEP-PRISM project. The task uses the preceding 24 hours of five-minute proton-flux and XRS-B observations to predict SEP occurrence in the following 24 hours.

The package intentionally excludes raw data, trained model files, cached embeddings, result folders, duplicate notebooks, chronological-split trials, TabPFN trials, and partial-fine-tuning experiments. Those are not required to reproduce the final project workflow.

## Included workflow

1. Inspect the data and create a locked random-stratified 80/20 split.
2. Compare 6-, 12-, and 24-hour histories on development data.
3. Compare log10, per-window min-max, and per-window z-score normalization.
4. Compare imbalance strategies and freeze 1:5 undersampling.
5. Evaluate RF, logistic regression, TSF, Random Shapelets + Ridge, and MiniRocket + Ridge. Score the independent test set only after choices are frozen.
6. Produce TSF and Random Shapelets explanation figures.
7. Optionally evaluate frozen Mantis, NuTime, and MOMENT-global encoders with a Ridge classifier using the same locked split.

## Project layout

```text
notebooks/                     Staged six-notebook workflow
src/runners/                   Reusable command-line experiment runners
docs/RUNBOOK.md                Environment setup and server commands
build_notebooks.py             Rebuild the staged notebooks, if needed
requirements.txt               Core conventional-model environment
```

## Core setup

```bash
cd ~/Prashant/sep-prism-code
~/miniconda3/envs/prashant_ts/bin/python -m pip install -r requirements.txt
export PYTHONPATH=src/runners:$PYTHONPATH
export SEP_DATA_ROOT=/home/dmlab/Prashant/sep_prism_data
```

Open and run the notebooks in numerical order with the `prashant_ts` kernel. Notebook 05 deliberately has `RUN_FINAL_TEST = False`: change it to `True` only after development choices are frozen, then score the independent test set once. Details and command-line equivalents are in `docs/RUNBOOK.md`.

## Data contract

The runners expect the processed SEP-PRISM data layout used at `/home/dmlab/Prashant/sep_prism_data`. The label column is `Future_OSEP_label`. The code reads the two final channels used in the report: proton flux and XRS-B, at five-minute cadence.

## Foundation-model note

The three frozen-encoder runners require their existing server environments:

- Mantis: `~/Prashant/.venv_mantis`
- MOMENT and NuTime: `~/miniconda3/envs/moment`
- NuTime also requires a separately cloned NuTime repository and its `ckpt/checkpoint_bias9.pth` checkpoint. SEP-PRISM's small, project-specific adapter is included at `external_adapters/nutime/sep_prism_nutime_adapter.py`.

The external NuTime source/checkpoint and pretrained Mantis/MOMENT files are intentionally not vendored into this repository. See the runbook and `environments/` for setup commands and package lists.
