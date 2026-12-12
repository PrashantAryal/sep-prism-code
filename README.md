# Interpretable Raw Time-Series Learning for Solar Energetic Particle (SEP) Prediction

This folder contains the cleaned, reproducible code used for the final SEP-PRISM project. The task uses the preceding 24 hours of five-minute proton-flux and XRS-B observations to predict SEP occurrence in the following 24 hours.

The package intentionally excludes raw data, trained model files, cached embeddings, result folders, duplicate notebooks, chronological-split trials, TabPFN trials, and partial-fine-tuning experiments. Those are not required to reproduce the final project workflow.

## Included workflow

1. Inspect the data and create a locked random-stratified 80/20 split.
2. Compare log10, per-window min-max, and per-window z-score normalization.
3. Compare imbalance strategies and freeze 1:5 undersampling.
4. Evaluate RF, logistic regression, TSF, Random Shapelets + Ridge, and MiniRocket + Ridge. Score the independent test set only after choices are frozen.
5. Produce TSF and Random Shapelets explanation figures.
6. Optionally evaluate frozen Mantis, NuTime, and MOMENT-global encoders with a Ridge classifier using the same locked split.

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

## Data

The data are not included in this repository. Download the processed **SEP-PRISM Data** release from [Zenodo (DOI: 10.5281/zenodo.21297634)](https://doi.org/10.5281/zenodo.21297634), then set `SEP_DATA_ROOT` to the local processed-data directory. See [data/README.md](data/README.md) for the expected setup.

## Data contract

The runners expect the processed SEP-PRISM data layout used at `/home/dmlab/Prashant/sep_prism_data`. The label column is `Future_OSEP_label`. The code reads the two final channels used in the report: proton flux and XRS-B, at five-minute cadence.

## Optional foundation-model experiments

This repository also includes optional runners for frozen Mantis, MOMENT, and NuTime encoders.

The main conventional SEP-PRISM workflow does not require these dependencies. To reproduce the optional transfer-learning experiments, install the model-specific environments and obtain the pretrained model files described in `docs/RUNBOOK.md`.
