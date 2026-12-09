#!/usr/bin/env python3
"""SEP/NSEP experiments using only the current 24-hour history window.

The default input is 288 five-minute proton-flux and XRS-B samples.  Hybrid
experiments append daily flare, CME, and magnetic summary groups, while keeping
the same stratified train/validation/test split and training undersample.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split


FIVE_MINUTES = pd.Timedelta(minutes=5)
SAMPLES_PER_DAY = 288

EXPERIMENTS = OrderedDict(
    [
        # Paper-style tabular baseline: one 24-hour summary vector per example.
        ("daily_summary_s_pfxf", (False, ("magnetic", "proton", "xray", "flare"))),
        # Raw-sequence baseline: the RF sees 576 individual five-minute positions.
        ("raw_pf_xrs", (True, ())),
        ("raw_pf_xrs_flare", (True, ("flare",))),
        ("raw_pf_xrs_flare_cme", (True, ("flare", "cme"))),
        ("raw_pf_xrs_flare_cme_magnetic", (True, ("flare", "cme", "magnetic"))),
    ]
)


def positive_int(value: str) -> int:
    integer = int(value)
    if integer < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return integer


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        type=Path,
        required=True,
        help="Directory containing 'Analyzed Data' and 'Processed Data'.",
    )
    parser.add_argument(
        "--results-dir", type=Path, default=Path("results"), help="Output directory."
    )
    parser.add_argument(
        "--experiment",
        choices=["all", *EXPERIMENTS],
        default="all",
        help="Experiment to run.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trees", type=positive_int, default=800)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument(
        "--negative-per-positive",
        type=positive_int,
        default=5,
        help="Training-only random undersampling ratio (default: 1 SEP to 5 NSEP).",
    )
    return parser.parse_args()


def read_windows(data_root: Path) -> pd.DataFrame:
    path = data_root / "Analyzed Data" / "rolling_combinded_seq_24hours.csv"
    # Retain the daily summary columns as optional hybrid inputs. The raw model
    # itself only consumes window boundaries and Future_OSEP_label.
    windows = pd.read_csv(path)
    required = {"window_begin", "window_end", "Future_OSEP_label"}
    missing = required.difference(windows.columns)
    if missing:
        raise ValueError(f"Window table is missing required columns: {sorted(missing)}")
    for column in ["window_begin", "window_end"]:
        windows[column] = pd.to_datetime(windows[column], utc=True)
    windows["Future_OSEP_label"] = windows["Future_OSEP_label"].astype(np.int8)
    if windows.empty:
        raise ValueError("Window table contains no examples.")
    if not windows["Future_OSEP_label"].isin([0, 1]).all():
        raise ValueError("Future_OSEP_label must contain only binary 0/1 labels.")
    if not windows["window_begin"].is_monotonic_increasing:
        windows = windows.sort_values("window_begin").reset_index(drop=True)
    return windows


def read_regular_series(path: Path, value_column: str) -> pd.Series:
    if not path.is_file():
        raise FileNotFoundError(f"Required raw-series file does not exist: {path}")
    frame = pd.read_csv(path, usecols=["time_posix", value_column])
    frame["time_posix"] = pd.to_datetime(frame["time_posix"], utc=True)
    # Retain the most recently supplied value if the source contains a duplicate time.
    series = frame.groupby("time_posix", sort=True)[value_column].last()
    return series.astype(float)


def make_raw_features(data_root: Path, windows: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Create [proton 288 values, XRS 288 values] for each daily example."""
    processed = data_root / "Processed Data"
    proton = read_regular_series(processed / "GOESHAPI_ProtonFlux.csv", "ProtonFlux")
    xrs = read_regular_series(processed / "Merged_XRays.csv", "xrsb")

    durations = windows["window_end"] - windows["window_begin"]
    if not durations.eq(pd.Timedelta(days=1)).all():
        raise ValueError("Every input window must span exactly 24 hours.")

    grid_start = windows["window_begin"].min()
    grid_end = windows["window_end"].max() - FIVE_MINUTES
    grid = pd.date_range(grid_start, grid_end, freq="5min", tz="UTC")

    proton_values = proton.reindex(grid).to_numpy(dtype=np.float32)
    xrs_values = xrs.reindex(grid).to_numpy(dtype=np.float32)

    offsets = (windows["window_begin"] - grid_start) / FIVE_MINUTES
    if not np.allclose(offsets, np.round(offsets)):
        raise ValueError("Input-window starts must align to the five-minute raw-data grid.")
    starts = np.round(offsets).astype(int).to_numpy()
    pf_rows = np.stack([proton_values[i : i + SAMPLES_PER_DAY] for i in starts])
    xrs_rows = np.stack([xrs_values[i : i + SAMPLES_PER_DAY] for i in starts])
    if pf_rows.shape[1] != SAMPLES_PER_DAY or xrs_rows.shape[1] != SAMPLES_PER_DAY:
        raise ValueError("At least one 24-hour input window does not contain 288 samples.")

    # Physical floors only prevent log(0); they do not use information from other windows.
    pf_rows = np.where(np.isfinite(pf_rows), np.log10(np.maximum(pf_rows, 1e-6)), np.nan)
    xrs_rows = np.where(np.isfinite(xrs_rows), np.log10(np.maximum(xrs_rows, 1e-12)), np.nan)

    ages = list(range(24 * 60 - 5, -1, -5))
    names = [f"pf_age_{age:04d}m" for age in ages] + [f"xrs_age_{age:04d}m" for age in ages]
    return np.hstack([pf_rows, xrs_rows]), names


def development_only(
    windows: pd.DataFrame,
    raw_x: np.ndarray,
    split_manifest: Path | None,
    label_column: str,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Restrict an experiment to rows marked ``development`` in a locked manifest.

    The row order in the manifest is verified before subsetting so accidental
    mixing of a manifest and a different data table fails loudly.
    """
    if split_manifest is None:
        return windows.reset_index(drop=True), raw_x
    manifest = pd.read_csv(split_manifest)
    required = {"source_window_row", "dataset_role", label_column}
    missing = required.difference(manifest.columns)
    if missing:
        raise ValueError(f"Split manifest is missing columns: {sorted(missing)}")
    if len(manifest) != len(windows):
        raise ValueError("Split manifest length does not match the window table.")
    source_rows = manifest["source_window_row"].to_numpy(dtype=int)
    if not np.array_equal(source_rows, np.arange(len(windows))):
        raise ValueError("Split manifest source_window_row values do not match this window table.")
    manifest_y = pd.to_numeric(manifest[label_column], errors="raise").to_numpy(dtype=np.int8)
    window_y = pd.to_numeric(windows[label_column], errors="raise").to_numpy(dtype=np.int8)
    if not np.array_equal(manifest_y, window_y):
        raise ValueError("Split manifest labels do not match the window table.")
    development = np.flatnonzero(manifest["dataset_role"].to_numpy() == "development")
    if len(development) == 0:
        raise ValueError("Split manifest contains no development rows.")
    return windows.iloc[development].reset_index(drop=True), raw_x[development]


def summary_groups(windows: pd.DataFrame) -> dict[str, list[str]]:
    columns = windows.columns.tolist()
    return {
        "flare": [column for column in columns if column.startswith("Flare_")],
        # ProtonFlux_label is constant 1 in the daily table, so it carries no
        # information and is deliberately excluded.
        "proton": [
            column
            for column in columns
            if column in {"ProtonFlux_min", "ProtonFlux_avg", "ProtonFlux_max"}
        ],
        "xray": [column for column in columns if column.startswith("XRSB_")],
        # The paper's C group is the fused CDAWDONKI/DONKI-like group, not CDAWCME.
        "cme": [column for column in columns if column.startswith("DONKICME_")],
        # Full magnetic context S; intentionally excludes flare-matched SHARP_AR subset.
        "magnetic": [
            column
            for column in columns
            if column.startswith("SHARP_") and not column.startswith("SHARP_AR_")
        ],
    }


def split_fingerprint(windows: pd.DataFrame) -> str:
    """Identify the ordered examples used to create a reusable split."""
    identity = windows[["window_begin", "window_end", "Future_OSEP_label"]].copy()
    hashed = pd.util.hash_pandas_object(identity, index=False).to_numpy().tobytes()
    return hashlib.sha256(hashed).hexdigest()


def load_or_make_splits(
    y: np.ndarray, split_file: Path, seed: int, fingerprint: str
) -> dict[str, np.ndarray]:
    if split_file.exists():
        with np.load(split_file) as saved:
            expected = {"train", "validation", "test"}
            missing = expected.difference(saved.files)
            if missing:
                raise ValueError(f"Split file is missing arrays: {sorted(missing)}")
            splits = {name: np.asarray(saved[name], dtype=int) for name in expected}
        all_indices = np.concatenate(list(splits.values()))
        if (
            len(all_indices) != len(y)
            or np.any(all_indices < 0)
            or np.any(all_indices >= len(y))
            or len(np.unique(all_indices)) != len(y)
        ):
            raise ValueError(f"Existing split file is not a valid partition of {len(y)} samples: {split_file}")
        metadata_path = split_file.with_name("split_metadata.json")
        if metadata_path.exists():
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            if metadata.get("dataset_fingerprint") != fingerprint:
                raise ValueError(
                    "Existing split file belongs to different ordered data. "
                    "Use a new --results-dir."
                )
            if metadata.get("seed") != seed:
                raise ValueError(
                    f"Existing split file was created with seed={metadata.get('seed')}, not {seed}. "
                    "Use the original seed or a new --results-dir."
                )
        return splits

    all_index = np.arange(len(y))
    train_val, test = train_test_split(
        all_index, test_size=0.20, stratify=y, random_state=seed
    )
    train, validation = train_test_split(
        train_val, test_size=0.25, stratify=y[train_val], random_state=seed
    )
    split_file.parent.mkdir(parents=True, exist_ok=True)
    np.savez(split_file, train=train, validation=validation, test=test)
    metadata = {
        "seed": seed,
        "n_examples": int(len(y)),
        "n_sep": int(y.sum()),
        "dataset_fingerprint": fingerprint,
    }
    split_file.with_name("split_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    return {"train": train, "validation": validation, "test": test}


def undersample_training(index: np.ndarray, y: np.ndarray, negative_per_positive: int, seed: int) -> np.ndarray:
    positives = index[y[index] == 1]
    negatives = index[y[index] == 0]
    desired_negatives = min(len(negatives), len(positives) * negative_per_positive)
    rng = np.random.default_rng(seed)
    chosen_negatives = rng.choice(negatives, size=desired_negatives, replace=False)
    chosen = np.concatenate([positives, chosen_negatives])
    rng.shuffle(chosen)
    return chosen


def confusion_rates(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float | int]:
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    pod = tp / (tp + fn) if tp + fn else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    far = fp / (tp + fp) if tp + fp else 0.0
    tss = pod - fpr
    denominator = (tp + fn) * (fn + tn) + (tp + fp) * (fp + tn)
    hss = 2 * (tp * tn - fn * fp) / denominator if denominator else 0.0
    return {"tp": tp, "tn": tn, "fp": fp, "fn": fn, "pod": pod, "fpr": fpr, "far": far, "tss": tss, "hss": hss}


def choose_threshold(y_validation: np.ndarray, probabilities: np.ndarray) -> float:
    candidates = np.arange(0.05, 0.951, 0.01)
    scored = []
    for threshold in candidates:
        rates = confusion_rates(y_validation, (probabilities >= threshold).astype(np.int8))
        # Same style as the paper: avoid trading a large TSS for a very poor HSS or vice versa.
        scored.append((min(rates["tss"], rates["hss"]), threshold))
    return max(scored)[1]


def evaluate(y_true: np.ndarray, probabilities: np.ndarray, threshold: float) -> dict[str, float | int]:
    predicted = (probabilities >= threshold).astype(np.int8)
    results = confusion_rates(y_true, predicted)
    results.update(
        {
            "threshold": float(threshold),
            "roc_auc": float(roc_auc_score(y_true, probabilities)),
            # Average precision (AP) is the standard scalar summary of a
            # precision-recall curve; it is commonly labelled PR-AUC.
            "average_precision": float(average_precision_score(y_true, probabilities)),
            "precision": float(precision_score(y_true, predicted, zero_division=0)),
            "recall": float(recall_score(y_true, predicted, zero_division=0)),
            "f1": float(f1_score(y_true, predicted, zero_division=0)),
            "accuracy": float(accuracy_score(y_true, predicted)),
            "balanced_accuracy": float(balanced_accuracy_score(y_true, predicted)),
            "brier_score": float(brier_score_loss(y_true, probabilities)),
        }
    )
    return results


def run_experiment(
    name: str,
    include_raw: bool,
    extra_groups: tuple[str, ...],
    raw_x: np.ndarray | None,
    raw_names: list[str],
    windows: pd.DataFrame,
    splits: dict[str, np.ndarray],
    args: argparse.Namespace,
) -> dict[str, float | int | str]:
    group_columns = summary_groups(windows)
    missing_groups = [group for group in extra_groups if not group_columns[group]]
    if missing_groups:
        raise ValueError(f"No columns were found for requested feature groups: {missing_groups}")
    extra_columns = [column for group in extra_groups for column in group_columns[group]]
    if include_raw and raw_x is None:
        raise ValueError(f"{name} requires raw proton/XRS features, but they were not loaded.")
    if extra_columns:
        daily_x = windows[extra_columns].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)
        x = np.hstack([raw_x, daily_x]) if include_raw else daily_x
    else:
        if not include_raw:
            raise ValueError(f"{name} has neither raw nor daily input features.")
        x = raw_x
    names = (raw_names if include_raw else []) + extra_columns
    y = windows["Future_OSEP_label"].to_numpy(dtype=np.int8)

    train_index = undersample_training(
        splits["train"], y, args.negative_per_positive, args.seed
    )
    validation_index = splits["validation"]
    test_index = splits["test"]

    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    x_train = imputer.fit_transform(x[train_index])
    x_validation = imputer.transform(x[validation_index])
    x_test = imputer.transform(x[test_index])

    model = RandomForestClassifier(
        n_estimators=args.trees,
        max_features="sqrt",
        random_state=args.seed,
        n_jobs=args.n_jobs,
        class_weight=None,  # Training undersampling already handles imbalance.
    )
    model.fit(x_train, y[train_index])
    validation_probability = model.predict_proba(x_validation)[:, 1]
    threshold = choose_threshold(y[validation_index], validation_probability)
    test_probability = model.predict_proba(x_test)[:, 1]
    metrics = evaluate(y[test_index], test_probability, threshold)
    metrics.update(
        {
            "experiment": name,
            "n_features": len(names),
            "train_rows_after_undersampling": len(train_index),
            "train_sep": int(y[train_index].sum()),
            "train_nsep": int((y[train_index] == 0).sum()),
            "validation_sep": int(y[validation_index].sum()),
            "test_sep": int(y[test_index].sum()),
        }
    )

    experiment_dir = args.results_dir / name
    experiment_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {"feature": names, "importance": model.feature_importances_}
    ).sort_values("importance", ascending=False).to_csv(experiment_dir / "feature_importance.csv", index=False)
    prediction = windows.loc[test_index, ["window_begin", "window_end", "Future_OSEP_label"]].copy()
    prediction["probability_sep"] = test_probability
    prediction["prediction_sep"] = (test_probability >= threshold).astype(np.int8)
    prediction.to_csv(experiment_dir / "test_predictions.csv", index=False)
    (experiment_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def main() -> None:
    args = arguments()
    args.data_root = args.data_root.expanduser().resolve()
    args.results_dir = args.results_dir.expanduser().resolve()
    windows = read_windows(args.data_root)
    y = windows["Future_OSEP_label"].to_numpy(dtype=np.int8)
    splits = load_or_make_splits(
        y, args.results_dir / "splits.npz", args.seed, split_fingerprint(windows)
    )

    chosen = (
        list(EXPERIMENTS.items())
        if args.experiment == "all"
        else [(args.experiment, EXPERIMENTS[args.experiment])]
    )
    if any(include_raw for _, (include_raw, _) in chosen):
        raw_x, raw_names = make_raw_features(args.data_root, windows)
    else:
        raw_x, raw_names = None, []
    results = [
        run_experiment(name, include_raw, groups, raw_x, raw_names, windows, splits, args)
        for name, (include_raw, groups) in chosen
    ]
    summary = pd.DataFrame(results).sort_values("experiment")
    args.results_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.results_dir / "summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
