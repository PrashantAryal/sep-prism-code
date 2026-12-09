# SEP-PRISM server runbook

Run every command from the project root unless the command says otherwise.

```bash
cd ~/Prashant/sep-prism-code
export SEP_DATA_ROOT=/home/dmlab/Prashant/sep_prism_data
export PYTHONPATH=src/runners:$PYTHONPATH
SEP_PY=~/miniconda3/envs/prashant_ts/bin/python
```

## Conventional-model workflow

Run notebooks `01` through `06` in numerical order with the `prashant_ts` kernel. The notebook sequence creates outputs under `results/`.

The final model settings used in the presentation are:

```text
HISTORY_HOURS = 24
NORMALIZATION = log10
NEGATIVE_PER_POSITIVE = 5
models = RF, LR, TSF, Random Shapelets + Ridge, MiniRocket + Ridge
```

Do not run the final test while comparing settings. In Notebook 05, retain:

```python
RUN_FINAL_TEST = False
```

After the development choices are final, set it to `True` and use a fresh run name. The runner writes model bundles, test predictions, and metrics beneath `results/<run-name>/`.

## TSF explanations

After a final conventional-model run has saved `tsf_final.joblib` and `final_test_predictions.csv`, run:

```bash
$SEP_PY src/runners/explain_tsf_random_holdout.py \
  --data-root "$SEP_DATA_ROOT" \
  --run-dir results/final_24h_log10_1to5 \
  --output-dir results/final_24h_log10_1to5/tsf_explanations \
  --history-hours 24 \
  --top-intervals 3 \
  --max-cumulative-intervals 20 \
  --case-row 5544
```

This writes the local interval overlay, channel-occlusion table/plot, and cumulative interval-masking plot. These are model-sensitivity checks, not physical-causality claims.

## Frozen Mantis + Ridge

```bash
MANTIS_PY=~/Prashant/.venv_mantis/bin/python
export HF_HOME=~/Prashant/hf_cache

$MANTIS_PY src/runners/run_mantis_ridge_development_cv.py \
  --data-root "$SEP_DATA_ROOT" \
  --split-dir results/splits/final_holdout_20pct \
  --results-dir results \
  --run-name final_mantis8m_pretrained_ridge_24h_log10_1to5 \
  --label-column Future_OSEP_label \
  --history-hours 24 --folds 5 --negative-per-positive 5 \
  --encoder-init pretrained --head ridge --device cuda --seed 42 \
  --run-final-test
```

## Frozen MOMENT-global + Ridge

```bash
MOMENT_PY=~/miniconda3/envs/moment/bin/python
export HF_HOME=~/Prashant/hf_cache

$MOMENT_PY src/runners/run_moment_global_ridge_development_cv.py \
  --data-root "$SEP_DATA_ROOT" \
  --split-dir results/splits/final_holdout_20pct \
  --results-dir results \
  --run-name final_moment_global_pretrained_ridge_24h_log10_1to5 \
  --label-column Future_OSEP_label \
  --history-hours 24 --folds 5 --negative-per-positive 5 \
  --encoder-init pretrained --classifier ridge --batch-size 128 \
  --device cuda --seed 42 --run-final-test
```

MOMENT-global applies log10 plus development-fitted global per-channel scaling, disables MOMENT's per-window RevIN layer, and freezes the pretrained encoder. Only Ridge is trained.

## Frozen NuTime + Ridge

```bash
NUTIME_PY=~/miniconda3/envs/moment/bin/python

$NUTIME_PY src/runners/run_nutime_ridge_development_cv.py \
  --data-root "$SEP_DATA_ROOT" \
  --split-dir results/splits/final_holdout_20pct \
  --results-dir results \
  --run-name final_nutime_pretrained_ridge_24h_log10_1to5 \
  --nutime-root /home/dmlab/Prashant/NuTime \
  --nutime-adapter-root external_adapters/nutime \
  --label-column Future_OSEP_label \
  --history-hours 24 --encoder-init pretrained --folds 5 \
  --negative-per-positive 5 --batch-size 128 --device cuda --seed 42 \
  --run-final-test
```

NuTime has a fixed 288-step pretrained configuration. Therefore, use it only for the 24-hour window at five-minute cadence. Its minimal SEP-PRISM adapter is bundled at `external_adapters/nutime/sep_prism_nutime_adapter.py`; NuTime itself and `ckpt/checkpoint_bias9.pth` must be installed separately.

## Environments

The conventional workflow uses `requirements.txt` (identical requirements are also in `environments/conventional-requirements.txt`). The frozen-encoder experiments have separate package lists:

```bash
python -m pip install -r environments/mantis-requirements.txt
python -m pip install -r environments/moment-requirements.txt
python -m pip install -r environments/nutime-requirements.txt
```

Install a CUDA-compatible PyTorch build for the server before the Mantis, MOMENT, or NuTime requirement list. NuTime also requires a separately cloned NuTime repository and its published checkpoint; install that checkout's own requirements before running the SEP-PRISM NuTime command.
