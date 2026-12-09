#!/usr/bin/env python3
"""Matched raw-input and simple-window-statistic RF/LR baselines.

Each example is the previous 24 hours of log proton flux and log XRS-B. Choose
either all 576 raw five-minute values (2 channels x 288 samples) or exactly
six window statistics (mean, median, standard deviation per channel). No
paper daily summary, flare, CME, magnetic, shapelet, or TSF interval features
are used. The script uses the same random-stratified outer CV and training-only
1:5 undersampling protocol as the random-shapelet experiment.
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegressionCV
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
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from run_experiments import confusion_rates, make_raw_features, read_windows, undersample_training


def positive_int(value: str) -> int:
    integer = int(value)
    if integer < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return integer


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--run-name", default="raw_input_baselines_cv")
    parser.add_argument("--label-column", default="Future_OSEP_label")
    parser.add_argument(
        "--representation",
        choices=(
            "raw_5min",
            "window_stats",
            "window_stats_min_mean_max",
            "window_stats_minmax",
            "window_stats_extended",
        ),
        default="raw_5min",
        help=("raw_5min: all 576 samples; window_stats: mean, median, and SD per "
              "channel; window_stats_min_mean_max: paper-style min/mean/max; "
              "window_stats_minmax: mean/median/SD plus min/max; "
              "window_stats_extended: mean/median/SD plus min, max, and slope."),
    )
    parser.add_argument("--models", nargs="+", choices=("random_forest", "logistic_regression"),
                        default=["random_forest", "logistic_regression"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--folds", type=positive_int, default=5)
    parser.add_argument("--negative-per-positive", type=positive_int, default=5)
    parser.add_argument("--rf-trees", type=positive_int, default=800)
    parser.add_argument("--logistic-cs", type=positive_int, default=10)
    parser.add_argument("--max-iter", type=positive_int, default=5000)
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="Fixed held-out SEP probability threshold; default 0.5.")
    return parser.parse_args()


def window_statistics(
    raw_x: np.ndarray, statistic_names: list[str], include_slope: bool
) -> tuple[np.ndarray, list[str]]:
    """Return simple per-channel statistics over an equal-length PF/XRS window."""
    if raw_x.ndim != 2 or raw_x.shape[1] == 0 or raw_x.shape[1] % 2:
        raise ValueError("Expected flattened data with two equal-length PF and XRS-B channels.")
    values = raw_x.reshape(len(raw_x), 2, raw_x.shape[1] // 2)
    # An entirely missing channel remains NaN and is subsequently imputed from
    # the training fold only, just as in the raw-input representation.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        mean = np.nanmean(values, axis=2)
        median = np.nanmedian(values, axis=2)
        standard_deviation = np.nanstd(values, axis=2)
        minimum = np.nanmin(values, axis=2)
        maximum = np.nanmax(values, axis=2)
    statistic_values = {
        "minimum": minimum,
        "mean": mean,
        "median": median,
        "standard_deviation": standard_deviation,
        "maximum": maximum,
    }
    per_channel = [statistic_values[name] for name in statistic_names]
    if include_slope:
        # Ordinary-least-squares slope in log-flux units per five-minute step,
        # computed separately for each window/channel using its finite samples.
        time = np.arange(values.shape[2], dtype=np.float64)
        finite = np.isfinite(values)
        n = finite.sum(axis=2)
        sum_t = np.sum(finite * time, axis=2)
        sum_y = np.nansum(values, axis=2)
        sum_ty = np.nansum(values * time, axis=2)
        sum_t_squared = np.sum(finite * time * time, axis=2)
        denominator = n * sum_t_squared - sum_t * sum_t
        slope = np.divide(
            n * sum_ty - sum_t * sum_y,
            denominator,
            out=np.full_like(sum_y, np.nan, dtype=np.float64),
            where=(n >= 2) & (denominator != 0),
        )
        per_channel.append(slope)
        statistic_names.append("slope_per_5min")
    stats = np.column_stack([item[:, channel] for channel in range(2) for item in per_channel]).astype(np.float32)
    names = [f"{prefix}_{name}" for prefix in ("pf", "xrs") for name in statistic_names]
    return stats, names


def evaluate(y_true: np.ndarray, probability: np.ndarray, threshold: float) -> dict[str, float | int]:
    predicted = (probability >= threshold).astype(np.int8)
    result = confusion_rates(y_true, predicted)
    result.update(
        {
            "threshold": float(threshold),
            "roc_auc": float(roc_auc_score(y_true, probability)),
            "average_precision": float(average_precision_score(y_true, probability)),
            "precision": float(precision_score(y_true, predicted, zero_division=0)),
            "recall": float(recall_score(y_true, predicted, zero_division=0)),
            "f1": float(f1_score(y_true, predicted, zero_division=0)),
            "accuracy": float(accuracy_score(y_true, predicted)),
            "balanced_accuracy": float(balanced_accuracy_score(y_true, predicted)),
            "brier_score": float(brier_score_loss(y_true, probability)),
        }
    )
    return result


def make_model(name: str, args: argparse.Namespace, fold: int):
    if name == "random_forest":
        return RandomForestClassifier(
            n_estimators=args.rf_trees,
            max_features="sqrt",
            class_weight=None,  # the training fold is already undersampled
            random_state=args.seed + fold,
            n_jobs=args.n_jobs,
        )
    if name == "logistic_regression":
        return LogisticRegressionCV(
            Cs=args.logistic_cs,
            cv=5,
            solver="lbfgs",
            scoring="average_precision",
            max_iter=args.max_iter,
            n_jobs=args.n_jobs,
            random_state=args.seed + fold,
        )
    raise ValueError(f"Unknown model: {name}")


def main() -> None:
    args = arguments()
    if not 0 <= args.threshold <= 1:
        raise ValueError("--threshold must be between 0 and 1.")
    args.data_root = args.data_root.expanduser().resolve()
    args.results_dir = args.results_dir.expanduser().resolve()
    output = args.results_dir / args.run_name
    output.mkdir(parents=True, exist_ok=True)

    windows = read_windows(args.data_root)
    if args.label_column not in windows.columns:
        raise ValueError(f"Label column {args.label_column!r} is absent.")
    y = pd.to_numeric(windows[args.label_column], errors="raise").to_numpy(dtype=np.int8)
    if not np.isin(y, [0, 1]).all():
        raise ValueError(f"{args.label_column} must be binary 0/1.")
    raw_x, raw_names = make_raw_features(args.data_root, windows)
    if args.representation == "raw_5min":
        x, feature_names = raw_x, raw_names
    else:
        statistic_names = {
            "window_stats": ["mean", "median", "standard_deviation"],
            "window_stats_min_mean_max": ["minimum", "mean", "maximum"],
            "window_stats_minmax": ["mean", "median", "standard_deviation", "minimum", "maximum"],
            "window_stats_extended": ["mean", "median", "standard_deviation", "minimum", "maximum"],
        }[args.representation]
        x, feature_names = window_statistics(
            raw_x,
            statistic_names=statistic_names,
            include_slope=args.representation == "window_stats_extended",
        )
    splitter = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)

    fold_rows: list[dict[str, float | int | str]] = []
    all_predictions = []
    for fold, (outer_train, test_index) in enumerate(splitter.split(x, y), start=1):
        train_index = undersample_training(
            outer_train, y, args.negative_per_positive, args.seed + fold
        )
        # Median values and scaling are fit on the undersampled training fold only.
        imputer = SimpleImputer(strategy="median", keep_empty_features=True)
        x_train = imputer.fit_transform(x[train_index]).astype(np.float32)
        x_test = imputer.transform(x[test_index]).astype(np.float32)

        for name in args.models:
            if name == "logistic_regression":
                scaler = StandardScaler()
                fit_train = scaler.fit_transform(x_train)
                fit_test = scaler.transform(x_test)
            else:
                fit_train, fit_test = x_train, x_test
            model = make_model(name, args, fold)
            model.fit(fit_train, y[train_index])
            sep_column = int(np.flatnonzero(model.classes_ == 1)[0])
            probability = model.predict_proba(fit_test)[:, sep_column]
            row = evaluate(y[test_index], probability, args.threshold)
            row.update(
                {
                    "model": name,
                    "fold": fold,
                    "representation": args.representation,
                    "n_features": len(feature_names),
                    "train_rows_after_undersampling": len(train_index),
                    "train_sep": int(y[train_index].sum()),
                    "train_nsep": int((y[train_index] == 0).sum()),
                    "test_sep": int(y[test_index].sum()),
                }
            )
            fold_rows.append(row)
            prediction = windows.loc[test_index, ["window_begin", "window_end", args.label_column]].copy()
            prediction = prediction.rename(columns={args.label_column: "target_label"})
            prediction["source_window_row"] = test_index
            prediction["model"] = name
            prediction["fold"] = fold
            prediction["sep_probability"] = probability
            prediction["prediction_sep"] = (probability >= args.threshold).astype(np.int8)
            all_predictions.append(prediction)
            print(f"{name}, fold {fold}/{args.folds}: " + json.dumps(row))

    results = pd.DataFrame(fold_rows).sort_values(["model", "fold"])
    report_columns = ["tss", "hss", "average_precision", "roc_auc", "precision", "recall", "f1"]
    summary = (
        results.groupby("model")[report_columns]
        .agg(["mean", "std"])
        .round(4)
    )
    summary_records = {
        str(model): {
            metric: {
                "mean": float(group[metric].mean()),
                "standard_deviation": float(group[metric].std(ddof=1)),
            }
            for metric in report_columns
        }
        for model, group in results.groupby("model")
    }
    protocol = {
        "label_column": args.label_column,
        "outer_split": f"random stratified {args.folds}-fold",
        "training_undersampling": f"1 SEP : {args.negative_per_positive} NSEP",
        "test_prevalence": "natural; never resampled",
        "input": (
            "576 raw features: log10 proton flux (288) + log10 XRS-B (288)"
            if args.representation == "raw_5min"
            else (
                "6 log-space window statistics: mean, median, and standard deviation for proton flux and XRS-B"
                if args.representation == "window_stats"
                else (
                    "6 log-space window statistics: minimum, mean, and maximum for proton flux and XRS-B"
                    if args.representation == "window_stats_min_mean_max"
                    else (
                    "10 log-space window statistics: mean, median, standard deviation, minimum, and maximum for proton flux and XRS-B"
                    if args.representation == "window_stats_minmax"
                    else "12 log-space window statistics: mean, median, standard deviation, minimum, maximum, and linear slope for proton flux and XRS-B"
                    )
                )
            )
        ),
        "summary_features": (
            "none" if args.representation == "raw_5min" else
            "mean, median, standard deviation only" if args.representation == "window_stats" else
            "minimum, mean, maximum only" if args.representation == "window_stats_min_mean_max" else
            "mean, median, standard deviation, minimum, maximum" if args.representation == "window_stats_minmax" else
            "mean, median, standard deviation, minimum, maximum, and linear slope"
        ),
        "missing_values": "training-fold median imputation",
        "random_forest": {"trees": args.rf_trees, "max_features": "sqrt"},
        "logistic_regression": {"standardisation": "training-fold StandardScaler", "C_selection": "5-fold CV on the training fold"},
        "threshold": args.threshold,
    }
    results.to_csv(output / "fold_metrics.csv", index=False)
    summary.to_csv(output / "summary_table.csv")
    pd.concat(all_predictions, ignore_index=True).to_csv(output / "oof_predictions.csv", index=False)
    (output / "summary.json").write_text(
        json.dumps({"protocol": protocol, "mean_and_standard_deviation": summary_records}, indent=2),
        encoding="utf-8",
    )
    (output / "configuration.json").write_text(json.dumps(vars(args), default=str, indent=2), encoding="utf-8")
    print("\nFive-fold mean +/- standard deviation:")
    print(summary.to_string())


if __name__ == "__main__":
    main()
