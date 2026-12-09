#!/usr/bin/env python3
"""Compare a fixed history length for Random Shapelets + Ridge.

The forecast target remains whether an SEP begins in the *next* 24 hours.
Only the input history changes: the final 6, 12, or 24 hours immediately
before the issue time.  All inputs are the existing log10 proton-flux and
XRS-B sequences.  Each fold undersamples only its training partition.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from numba import set_num_threads
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeClassifierCV
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from run_experiments import SAMPLES_PER_DAY, make_raw_features, read_windows, undersample_training
from run_random_shapelet_cv import sample_shapelets, score_metrics, transform_all_cases


def positive_int(value: str) -> int:
    integer = int(value)
    if integer < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return integer


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--run-name", default="random_shapelet_history_cv")
    parser.add_argument("--label-column", default="Future_OSEP_label")
    parser.add_argument("--history-hours", type=int, choices=(6, 12, 24), required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--folds", type=positive_int, default=5)
    parser.add_argument("--negative-per-positive", type=positive_int, default=5)
    parser.add_argument("--shapelets", type=positive_int, default=300)
    parser.add_argument("--lengths", type=positive_int, nargs="+", default=[9, 18, 36])
    parser.add_argument(
        "--alphas",
        type=float,
        nargs="+",
        default=np.logspace(-3, 3, 10).tolist(),
        help="Ridge regularisation values (default: ten log-spaced 1e-3..1e3).",
    )
    return parser.parse_args()


def select_history(raw_24h: np.ndarray, n_timepoints: int) -> np.ndarray:
    """Return the most recent n_timepoints from each 24-hour channel."""
    if raw_24h.shape[1] != 2 * SAMPLES_PER_DAY:
        raise ValueError("Expected [proton 288, XRS 288] raw feature layout.")
    proton = raw_24h[:, SAMPLES_PER_DAY - n_timepoints : SAMPLES_PER_DAY]
    xrs = raw_24h[:, 2 * SAMPLES_PER_DAY - n_timepoints :]
    return np.hstack([proton, xrs]).astype(np.float32)


def as_channels(flat: np.ndarray, n_timepoints: int) -> np.ndarray:
    return np.stack([flat[:, :n_timepoints], flat[:, n_timepoints:]], axis=1).astype(np.float32)


def main(args: argparse.Namespace | None = None) -> None:
    """Run the experiment from the CLI or directly from a notebook."""
    if args is None:
        args = arguments()
    args.data_root = args.data_root.expanduser().resolve()
    args.results_dir = args.results_dir.expanduser().resolve()
    output = args.results_dir / args.run_name
    output.mkdir(parents=True, exist_ok=True)
    set_num_threads(os.cpu_count() if args.n_jobs == -1 else args.n_jobs)

    n_timepoints = args.history_hours * 12
    if any(length > n_timepoints for length in args.lengths):
        raise ValueError(
            f"Every shapelet length must fit the {args.history_hours}-hour history "
            f"({n_timepoints} five-minute samples)."
        )

    windows = read_windows(args.data_root)
    if args.label_column not in windows.columns:
        raise ValueError(f"Missing binary label column: {args.label_column}")
    y = pd.to_numeric(windows[args.label_column], errors="raise").to_numpy(dtype=np.int8)
    if not np.isin(y, [0, 1]).all():
        raise ValueError(f"{args.label_column} must contain only 0/1.")

    raw_24h, _ = make_raw_features(args.data_root, windows)
    raw_x = select_history(raw_24h, n_timepoints)
    splitter = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)

    fold_rows: list[dict[str, float | int]] = []
    all_predictions: list[pd.DataFrame] = []
    for fold, (outer_train, test_index) in enumerate(splitter.split(raw_x, y), start=1):
        train_index = undersample_training(
            outer_train, y, args.negative_per_positive, args.seed + fold
        )
        imputer = SimpleImputer(strategy="median", keep_empty_features=True)
        imputer.fit(raw_x[train_index])
        x = as_channels(imputer.transform(raw_x).astype(np.float32), n_timepoints)

        rng = np.random.default_rng(args.seed + fold)
        shapelets, provenance = sample_shapelets(
            x=x,
            y=y,
            train_index=train_index,
            count=args.shapelets,
            lengths=args.lengths,
            channel_indices=(0, 1),
            variant_assignment="historical_alternating",
            rng=rng,
            n_timepoints=n_timepoints,
        )
        features = transform_all_cases(x, shapelets)
        scaler = StandardScaler()
        x_train = scaler.fit_transform(features[train_index])
        x_test = scaler.transform(features[test_index])
        classifier = RidgeClassifierCV(alphas=np.asarray(args.alphas, dtype=float))
        classifier.fit(x_train, y[train_index])
        scores = classifier.decision_function(x_test)

        metrics = score_metrics(y[test_index], scores)
        metrics.update(
            {
                "fold": fold,
                "history_hours": args.history_hours,
                "history_time_steps": n_timepoints,
                "train_rows_after_undersampling": len(train_index),
                "train_sep": int(y[train_index].sum()),
                "train_nsep": int((y[train_index] == 0).sum()),
                "test_sep": int(y[test_index].sum()),
                "ridge_alpha": float(classifier.alpha_),
            }
        )
        fold_rows.append(metrics)

        provenance.insert(0, "fold", fold)
        provenance["history_hours"] = args.history_hours
        provenance["distance_coefficient"] = classifier.coef_.ravel()[0::2]
        provenance["position_coefficient"] = classifier.coef_.ravel()[1::2]
        provenance.to_csv(output / f"shapelets_fold_{fold}.csv", index=False)

        prediction = windows.loc[test_index, ["window_begin", "window_end", args.label_column]].copy()
        prediction = prediction.rename(columns={args.label_column: "target_label"})
        prediction["source_window_row"] = test_index
        prediction["fold"] = fold
        prediction["history_hours"] = args.history_hours
        prediction["ridge_decision_score"] = scores
        prediction["prediction_sep"] = (scores >= 0).astype(np.int8)
        all_predictions.append(prediction)
        print(f"Fold {fold}/{args.folds}: " + json.dumps(metrics))

    fold_metrics = pd.DataFrame(fold_rows).sort_values("fold")
    metric_columns = ["tss", "hss", "average_precision", "roc_auc", "precision", "recall", "f1"]
    summary = {
        "experiment": "random_shapelet_history_cv",
        "history_hours": args.history_hours,
        "history_time_steps": n_timepoints,
        "folds": args.folds,
        "seed": args.seed,
        "mean": fold_metrics[metric_columns].mean().to_dict(),
        "standard_deviation": fold_metrics[metric_columns].std(ddof=1).to_dict(),
        "protocol": {
            "label_column": args.label_column,
            "input": "final history_hours immediately before issue; log10 proton flux and log10 XRS-B",
            "forecast_target": "SEP event begins in the next 24 hours",
            "training_imbalance": f"undersample SEP:NSEP = 1:{args.negative_per_positive}",
            "shapelets": args.shapelets,
            "shapelet_lengths_five_minute_steps": args.lengths,
            "test_prevalence": "natural; no resampling, fitting, or shapelet mining on test folds",
        },
    }
    fold_metrics.to_csv(output / "fold_metrics.csv", index=False)
    pd.concat(all_predictions, ignore_index=True).to_csv(output / "oof_predictions.csv", index=False)
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (output / "configuration.json").write_text(
        json.dumps(vars(args), indent=2, default=str), encoding="utf-8"
    )
    print("\nFive-fold mean +/- standard deviation:")
    print(fold_metrics[metric_columns].agg(["mean", "std"]).T.round(4))


if __name__ == "__main__":
    main()
