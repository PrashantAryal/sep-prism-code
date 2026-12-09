#!/usr/bin/env python3
"""Reproduce the historical random-shapelet + Ridge 5-fold experiment.

For each random stratified outer fold this script samples 300 real training
subsequences, alternating SEP/NSEP source cases.  Every shapelet supplies its
minimum sliding-window distance and best-match position, then a scaled
RidgeClassifierCV makes the SEP/NSEP decision at score >= 0.

This is intentionally distinct from run_shapelet_experiment.py: it does not
rank candidates by information gain and it does not use a Random Forest.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit, prange, set_num_threads
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeClassifierCV
from sklearn.metrics import accuracy_score, average_precision_score, balanced_accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from run_experiments import (
    SAMPLES_PER_DAY,
    confusion_rates,
    make_raw_features,
    read_windows,
    undersample_training,
)


EPSILON = 1e-8


def positive_int(value: str) -> int:
    integer = int(value)
    if integer < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return integer


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--run-name", default="random_shapelet_ridge_cv")
    parser.add_argument(
        "--label-column",
        default="Future_OSEP_label",
        help="Binary target column (default: Future_OSEP_label).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--folds", type=positive_int, default=5)
    parser.add_argument("--negative-per-positive", type=positive_int, default=5)
    parser.add_argument("--shapelets", type=positive_int, default=300)
    parser.add_argument(
        "--channels",
        choices=("both", "proton", "xrs"),
        default="both",
        help="Channels from which random shapelets may be sampled (default: both).",
    )
    parser.add_argument(
        "--variant-assignment",
        choices=("historical_alternating", "independent_balanced"),
        default="historical_alternating",
        help=(
            "How raw-level versus z-normalised variants are assigned. "
            "historical_alternating reproduces the prior 5-fold run; "
            "independent_balanced removes source-class/variant coupling."
        ),
    )
    parser.add_argument(
        "--lengths",
        type=positive_int,
        nargs="+",
        default=[9, 18, 36],
        help="Shapelet lengths in five-minute samples (default: 45, 90, 180 min).",
    )
    parser.add_argument(
        "--alphas",
        type=float,
        nargs="+",
        default=np.logspace(-3, 3, 10).tolist(),
        help="Ridge regularisation values (default: ten log-spaced 1e-3..1e3).",
    )
    return parser.parse_args()


def z_normalise(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    standard_deviation = float(values.std())
    if standard_deviation < EPSILON:
        return np.zeros_like(values, dtype=np.float32)
    return ((values - values.mean()) / standard_deviation).astype(np.float32)


@njit(parallel=True, cache=True)
def sliding_features(series: np.ndarray, shapelet: np.ndarray, z_normalised: bool) -> np.ndarray:
    """Return [minimum Euclidean distance, best-position fraction] for each case."""
    n_cases, n_timepoints = series.shape
    length = shapelet.shape[0]
    n_positions = n_timepoints - length + 1
    result = np.empty((n_cases, 2), dtype=np.float32)

    for case in prange(n_cases):
        best_squared_distance = np.inf
        best_position = 0
        for position in range(n_positions):
            if z_normalised:
                total = 0.0
                total_squared = 0.0
                for offset in range(length):
                    value = series[case, position + offset]
                    total += value
                    total_squared += value * value
                mean = total / length
                variance = total_squared / length - mean * mean
                standard_deviation = np.sqrt(max(variance, 0.0))
                squared_distance = 0.0
                if standard_deviation < EPSILON:
                    for offset in range(length):
                        squared_distance += shapelet[offset] * shapelet[offset]
                else:
                    for offset in range(length):
                        difference = (series[case, position + offset] - mean) / standard_deviation - shapelet[offset]
                        squared_distance += difference * difference
            else:
                squared_distance = 0.0
                for offset in range(length):
                    difference = series[case, position + offset] - shapelet[offset]
                    squared_distance += difference * difference
            if squared_distance < best_squared_distance:
                best_squared_distance = squared_distance
                best_position = position
        result[case, 0] = np.sqrt(best_squared_distance)
        result[case, 1] = best_position / max(n_timepoints - length, 1)
    return result


def sample_shapelets(
    x: np.ndarray,
    y: np.ndarray,
    train_index: np.ndarray,
    count: int,
    lengths: list[int],
    channel_indices: tuple[int, ...],
    variant_assignment: str,
    rng: np.random.Generator,
    n_timepoints: int | None = None,
) -> tuple[list[tuple[int, np.ndarray, bool]], pd.DataFrame]:
    """Alternately sample SEP/NSEP source subsequences and mixed raw/z variants."""
    sep_index = train_index[y[train_index] == 1]
    nsep_index = train_index[y[train_index] == 0]
    if len(sep_index) == 0 or len(nsep_index) == 0:
        raise ValueError("Each fold needs SEP and NSEP training cases to sample shapelets.")
    n_timepoints = SAMPLES_PER_DAY if n_timepoints is None else int(n_timepoints)
    if any(length > n_timepoints for length in lengths):
        raise ValueError(f"All shapelet lengths must be <= {n_timepoints}.")

    sampled: list[tuple[int, np.ndarray, bool]] = []
    provenance = []
    variants = np.array([True] * ((count + 1) // 2) + [False] * (count // 2))
    if variant_assignment == "independent_balanced":
        # Gives exactly half shape-only and half level-sensitive motifs while
        # making that choice independent of the source class.
        rng.shuffle(variants)
    for rank in range(count):
        # This ordering and the default variant assignment reproduce the
        # original 300-shapelet experiment used for the reported 5-fold row.
        source_class = rank % 2  # NSEP, SEP, NSEP, SEP, ...
        source_row = int(rng.choice(sep_index if source_class else nsep_index))
        # Preserve the historical RNG path for the two-channel reproduction.
        if channel_indices == (0, 1):
            channel = int(rng.integers(0, 2))
        else:
            channel = channel_indices[int(rng.integers(0, len(channel_indices)))]
        length = int(rng.choice(np.asarray(lengths)))
        start = int(rng.integers(0, n_timepoints - length + 1))
        normalised = bool(variants[rank])
        values = x[source_row, channel, start : start + length].copy()
        if normalised:
            values = z_normalise(values)
        sampled.append((channel, values, normalised))
        provenance.append(
            {
                "rank": rank + 1,
                "source_class": source_class,
                "source_row": source_row,
                "channel": "log_proton_flux" if channel == 0 else "log_xrsb",
                "length_steps": length,
                "length_minutes": length * 5,
                "start_position": start,
                "normalisation": "z_normalised" if normalised else "raw_level",
                "shapelet_values": json.dumps(values.astype(float).tolist()),
            }
        )
    return sampled, pd.DataFrame(provenance)


def transform_all_cases(x: np.ndarray, shapelets: list[tuple[int, np.ndarray, bool]]) -> np.ndarray:
    """Make 2 features (distance and location) for every random shapelet."""
    features = np.empty((len(x), 2 * len(shapelets)), dtype=np.float32)
    for number, (channel, values, normalised) in enumerate(shapelets):
        features[:, 2 * number : 2 * number + 2] = sliding_features(
            x[:, channel, :], values, normalised
        )
    return features


def score_metrics(y_true: np.ndarray, scores: np.ndarray) -> dict[str, float | int]:
    """Metrics for Ridge decision values; threshold 0 is the historical protocol."""
    predicted = (scores >= 0).astype(np.int8)
    result = confusion_rates(y_true, predicted)
    result.update(
        {
            "threshold_decision_score": 0.0,
            "roc_auc": float(roc_auc_score(y_true, scores)),
            "average_precision": float(average_precision_score(y_true, scores)),
            "precision": float(precision_score(y_true, predicted, zero_division=0)),
            "recall": float(recall_score(y_true, predicted, zero_division=0)),
            "f1": float(f1_score(y_true, predicted, zero_division=0)),
            "accuracy": float(accuracy_score(y_true, predicted)),
            "balanced_accuracy": float(balanced_accuracy_score(y_true, predicted)),
        }
    )
    return result


def main(args: argparse.Namespace | None = None) -> None:
    """Run the experiment from the CLI or directly from a notebook."""
    if args is None:
        args = arguments()
    args.data_root = args.data_root.expanduser().resolve()
    args.results_dir = args.results_dir.expanduser().resolve()
    output = args.results_dir / args.run_name
    output.mkdir(parents=True, exist_ok=True)
    set_num_threads(os.cpu_count() if args.n_jobs == -1 else args.n_jobs)

    windows = read_windows(args.data_root)
    if args.label_column not in windows.columns:
        raise ValueError(
            f"Label column {args.label_column!r} is absent. Available future labels include: "
            + ", ".join(column for column in windows.columns if column.startswith("Future_"))
        )
    y = pd.to_numeric(windows[args.label_column], errors="raise").to_numpy(dtype=np.int8)
    if not np.isin(y, [0, 1]).all():
        raise ValueError(f"{args.label_column} must be binary 0/1.")
    raw_x, _ = make_raw_features(args.data_root, windows)
    channel_indices = {
        "both": (0, 1),
        "proton": (0,),
        "xrs": (1,),
    }[args.channels]
    splitter = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)

    fold_rows = []
    all_predictions = []
    for fold, (outer_train, test_index) in enumerate(splitter.split(raw_x, y), start=1):
        # The historical 5-fold protocol uses the whole 80% outer-training
        # fold, then undersamples only that fold. Test data stays untouched.
        train_index = undersample_training(
            outer_train, y, args.negative_per_positive, args.seed + fold
        )
        imputer = SimpleImputer(strategy="median", keep_empty_features=True)
        imputer.fit(raw_x[train_index])
        filled = imputer.transform(raw_x).astype(np.float32)
        x = np.stack([filled[:, :SAMPLES_PER_DAY], filled[:, SAMPLES_PER_DAY:]], axis=1)

        rng = np.random.default_rng(args.seed + fold)
        shapelets, provenance = sample_shapelets(
            x, y, train_index, args.shapelets, args.lengths, channel_indices,
            args.variant_assignment, rng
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
                "train_rows_after_undersampling": len(train_index),
                "train_sep": int(y[train_index].sum()),
                "train_nsep": int((y[train_index] == 0).sum()),
                "test_sep": int(y[test_index].sum()),
                "ridge_alpha": float(classifier.alpha_),
            }
        )
        fold_rows.append(metrics)
        provenance.insert(0, "fold", fold)
        provenance["distance_coefficient"] = classifier.coef_.ravel()[0::2]
        provenance["position_coefficient"] = classifier.coef_.ravel()[1::2]
        provenance["distance_scaler_mean"] = scaler.mean_[0::2]
        provenance["distance_scaler_scale"] = scaler.scale_[0::2]
        provenance["position_scaler_mean"] = scaler.mean_[1::2]
        provenance["position_scaler_scale"] = scaler.scale_[1::2]
        provenance["distance_association"] = np.where(
            provenance["distance_coefficient"] < 0,
            "SEP_supporting_when_close",
            "NSEP_supporting_when_close",
        )
        provenance["absolute_distance_coefficient"] = provenance["distance_coefficient"].abs()
        provenance.to_csv(output / f"shapelets_fold_{fold}.csv", index=False)
        np.savez(
            output / f"preprocessing_fold_{fold}.npz",
            imputer_statistics=imputer.statistics_,
            ridge_intercept=classifier.intercept_,
        )

        prediction = windows.loc[test_index, ["window_begin", "window_end", args.label_column]].copy()
        prediction = prediction.rename(columns={args.label_column: "target_label"})
        prediction["source_window_row"] = test_index
        prediction["fold"] = fold
        prediction["ridge_decision_score"] = scores
        prediction["prediction_sep"] = (scores >= 0).astype(np.int8)
        all_predictions.append(prediction)
        print(f"Fold {fold}/{args.folds}: " + json.dumps(metrics))

    fold_metrics = pd.DataFrame(fold_rows).sort_values("fold")
    metric_columns = ["tss", "hss", "average_precision", "roc_auc", "precision", "recall", "f1"]
    summary = {
        "experiment": "random_shapelet_ridge_cv",
        "folds": args.folds,
        "seed": args.seed,
        "mean": fold_metrics[metric_columns].mean().to_dict(),
        "standard_deviation": fold_metrics[metric_columns].std(ddof=1).to_dict(),
        "protocol": {
            "label_column": args.label_column,
            "outer_split": "random stratified 5-fold",
            "training_undersampling": f"1 SEP : {args.negative_per_positive} NSEP",
            "shapelets": args.shapelets,
            "channels": args.channels,
            "lengths_steps": args.lengths,
            "variant_assignment": args.variant_assignment,
            "features_per_shapelet": ["minimum_distance", "best_match_position_fraction"],
            "classifier": "StandardScaler + RidgeClassifierCV",
            "decision_threshold": 0.0,
        },
    }
    fold_metrics.to_csv(output / "fold_metrics.csv", index=False)
    pd.concat(all_predictions, ignore_index=True).to_csv(output / "oof_predictions.csv", index=False)
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (output / "configuration.json").write_text(
        json.dumps(vars(args), default=str, indent=2), encoding="utf-8"
    )
    print("\nFive-fold mean ± standard deviation:")
    print(
        pd.DataFrame(
            {"mean": fold_metrics[metric_columns].mean(), "std": fold_metrics[metric_columns].std(ddof=1)}
        ).round(4).to_string()
    )


if __name__ == "__main__":
    main()
