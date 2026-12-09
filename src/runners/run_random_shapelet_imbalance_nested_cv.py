#!/usr/bin/env python3
"""Nested-CV imbalance selection for Random Shapelets + Ridge.

The input is fixed to the selected 24-hour log10 proton/XRS representation.
For every outer fold, all candidate imbalance strategies are compared by inner
CV only.  Mean inner-fold HSS selects one strategy (ties: TSS, then AP); that
choice is then evaluated once on the untouched outer test fold.

SMOTE operates on standardized *shapelet features*, never on raw time-series
samples. Gaussian augmentation adds small noise in log10-flux space to copies
of positive training windows only. Neither method ever sees validation/test
data.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from numba import set_num_threads
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeClassifierCV
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from run_experiments import SAMPLES_PER_DAY, development_only, make_raw_features, read_windows, undersample_training
from run_random_shapelet_cv import sample_shapelets, score_metrics, transform_all_cases


STRATEGIES = (
    "none",
    "class_weight_balanced",
    "undersample_1to10",
    "undersample_1to5",
    "undersample_1to1",
    "gaussian_oversample_1to5",
    "smote_shapelet_features_1to5",
)


def positive_int(value: str) -> int:
    integer = int(value)
    if integer < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return integer


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--run-name", default="random_shapelet_imbalance_nested_cv")
    parser.add_argument("--label-column", default="Future_OSEP_label")
    parser.add_argument("--split-manifest", type=Path, default=None, help="Optional locked split; use development rows only.")
    parser.add_argument("--history-hours", type=int, choices=(6, 12, 24), default=24)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--folds", type=positive_int, default=5, help="Outer folds.")
    parser.add_argument("--inner-folds", type=positive_int, default=3)
    parser.add_argument("--shapelets", type=positive_int, default=300)
    parser.add_argument("--lengths", type=positive_int, nargs="+", default=[9, 18, 36])
    parser.add_argument(
        "--gaussian-sigma",
        type=float,
        default=0.05,
        help="Standard deviation of Gaussian augmentation in log10-flux units.",
    )
    parser.add_argument("--strategies", nargs="+", choices=STRATEGIES, default=list(STRATEGIES))
    return parser.parse_args()


def as_channels(flat: np.ndarray, n_timepoints: int) -> np.ndarray:
    return np.stack(
        [flat[:, :n_timepoints], flat[:, n_timepoints:]], axis=1
    ).astype(np.float32)


def ratio_target_positive_count(y_train: np.ndarray, negative_per_positive: int = 5) -> int:
    n_negative = int((y_train == 0).sum())
    return int(np.ceil(n_negative / negative_per_positive))


def choose_real_training_indices(
    source_index: np.ndarray, y: np.ndarray, strategy: str, seed: int
) -> np.ndarray:
    if strategy == "undersample_1to10":
        return undersample_training(source_index, y, 10, seed)
    if strategy == "undersample_1to5":
        return undersample_training(source_index, y, 5, seed)
    if strategy == "undersample_1to1":
        return undersample_training(source_index, y, 1, seed)
    return source_index


def augment_positive_windows(
    x: np.ndarray, y: np.ndarray, sigma: float, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Oversample positives to 1:5 using noisy copies in log10-flux space."""
    target_positive = ratio_target_positive_count(y, 5)
    positive = np.flatnonzero(y == 1)
    needed = max(0, target_positive - len(positive))
    if needed == 0:
        return x, y
    source = rng.choice(positive, size=needed, replace=True)
    noise = rng.normal(0.0, sigma, size=(needed, x.shape[1], x.shape[2])).astype(np.float32)
    synthetic = (x[source] + noise).astype(np.float32)
    return np.concatenate([x, synthetic]), np.concatenate([y, np.ones(needed, dtype=np.int8)])


def fit_and_score(
    raw_flat: np.ndarray,
    y: np.ndarray,
    train_index: np.ndarray,
    score_index: np.ndarray,
    strategy: str,
    args: argparse.Namespace,
    random_seed: int,
) -> tuple[np.ndarray, dict[str, float | int]]:
    """Fit one strategy only on train_index and score score_index."""
    real_train = choose_real_training_indices(train_index, y, strategy, random_seed)
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    imputer.fit(raw_flat[real_train])
    n_timepoints = args.history_hours * 12
    x_all = as_channels(imputer.transform(raw_flat), n_timepoints)

    # Shapelets are always mined from real observed windows, never synthetic ones.
    rng = np.random.default_rng(random_seed)
    shapelets, _ = sample_shapelets(
        x=x_all,
        y=y,
        train_index=real_train,
        count=args.shapelets,
        lengths=args.lengths,
        channel_indices=(0, 1),
        variant_assignment="historical_alternating",
        rng=rng,
        n_timepoints=n_timepoints,
    )
    all_features = transform_all_cases(x_all, shapelets)
    real_features = all_features[real_train]
    real_y = y[real_train]
    score_features = all_features[score_index]

    if strategy == "gaussian_oversample_1to5":
        x_fit_raw, y_fit = augment_positive_windows(
            x_all[real_train], real_y, args.gaussian_sigma, rng
        )
        synthetic_features = transform_all_cases(x_fit_raw[len(real_train):], shapelets)
        fit_features = np.concatenate([real_features, synthetic_features])
    else:
        fit_features = real_features
        y_fit = real_y

    scaler = StandardScaler()
    # For SMOTE, scale original training data first so nearest-neighbor
    # interpolation is not dominated by one feature family.
    scaled_fit = scaler.fit_transform(fit_features)
    scaled_score = scaler.transform(score_features)

    if strategy == "smote_shapelet_features_1to5":
        target = ratio_target_positive_count(y_fit, 5)
        sampler = SMOTE(sampling_strategy={1: target}, random_state=random_seed, k_neighbors=5)
        scaled_fit, y_fit = sampler.fit_resample(scaled_fit, y_fit)

    class_weight = "balanced" if strategy == "class_weight_balanced" else None
    classifier = RidgeClassifierCV(
        alphas=np.logspace(-3, 3, 10), class_weight=class_weight
    )
    classifier.fit(scaled_fit, y_fit)
    scores = classifier.decision_function(scaled_score)
    return scores, {
        "real_training_rows": int(len(real_train)),
        "fitted_training_rows": int(len(y_fit)),
        "fitted_train_sep": int(y_fit.sum()),
        "fitted_train_nsep": int((y_fit == 0).sum()),
        "ridge_alpha": float(classifier.alpha_),
    }


def inner_screen(
    raw_flat: np.ndarray,
    y: np.ndarray,
    outer_train: np.ndarray,
    outer_fold: int,
    args: argparse.Namespace,
) -> tuple[str, list[dict[str, object]]]:
    splitter = StratifiedKFold(
        n_splits=args.inner_folds, shuffle=True, random_state=args.seed + 20_000 + outer_fold
    )
    records: list[dict[str, object]] = []
    for strategy_number, strategy in enumerate(args.strategies):
        for inner_fold, (relative_train, relative_validation) in enumerate(
            splitter.split(outer_train, y[outer_train]), start=1
        ):
            inner_train = outer_train[relative_train]
            inner_validation = outer_train[relative_validation]
            seed = args.seed + outer_fold * 10_000 + strategy_number * 100 + inner_fold
            scores, metadata = fit_and_score(
                raw_flat, y, inner_train, inner_validation, strategy, args, seed
            )
            records.append(
                {
                    "outer_fold": outer_fold,
                    "strategy": strategy,
                    "inner_fold": inner_fold,
                    **metadata,
                    **score_metrics(y[inner_validation], scores),
                }
            )
    inner = pd.DataFrame(records)
    ranking = (
        inner.groupby("strategy", as_index=False)[["hss", "tss", "average_precision"]]
        .mean()
        .sort_values(["hss", "tss", "average_precision"], ascending=False, kind="stable")
    )
    return str(ranking.iloc[0]["strategy"]), records


def main(args: argparse.Namespace | None = None) -> None:
    """Run the experiment from the CLI or directly from a notebook."""
    if args is None:
        args = arguments()
    if args.gaussian_sigma <= 0:
        raise ValueError("--gaussian-sigma must be positive.")
    args.data_root = args.data_root.expanduser().resolve()
    args.results_dir = args.results_dir.expanduser().resolve()
    output = args.results_dir / args.run_name
    output.mkdir(parents=True, exist_ok=True)
    set_num_threads(os.cpu_count() if args.n_jobs == -1 else args.n_jobs)

    windows = read_windows(args.data_root)
    if args.label_column not in windows:
        raise ValueError(f"Missing binary label column: {args.label_column}")
    raw_flat, _ = make_raw_features(args.data_root, windows)
    if args.split_manifest is not None:
        windows, raw_flat = development_only(windows, raw_flat, args.split_manifest, args.label_column)
    n_timepoints = args.history_hours * 12
    raw_flat = np.concatenate(
        [raw_flat[:, SAMPLES_PER_DAY - n_timepoints:SAMPLES_PER_DAY], raw_flat[:, 2 * SAMPLES_PER_DAY - n_timepoints:]], axis=1
    )
    y = pd.to_numeric(windows[args.label_column], errors="raise").to_numpy(dtype=np.int8)
    if not np.isin(y, [0, 1]).all():
        raise ValueError(f"{args.label_column} must be binary 0/1.")

    outer_splitter = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    inner_rows: list[dict[str, object]] = []
    outer_rows: list[dict[str, object]] = []
    predictions: list[pd.DataFrame] = []
    for outer_fold, (outer_train, outer_test) in enumerate(
        outer_splitter.split(raw_flat, y), start=1
    ):
        selected, rows = inner_screen(raw_flat, y, outer_train, outer_fold, args)
        inner_rows.extend(rows)
        scores, metadata = fit_and_score(
            raw_flat, y, outer_train, outer_test, selected, args, args.seed + outer_fold
        )
        row: dict[str, object] = {
            "outer_fold": outer_fold,
            "selected_strategy": selected,
            "test_sep": int(y[outer_test].sum()),
            **metadata,
            **score_metrics(y[outer_test], scores),
        }
        outer_rows.append(row)
        prediction = windows.loc[
            outer_test, ["window_begin", "window_end", args.label_column]
        ].rename(columns={args.label_column: "target_label"})
        prediction["source_window_row"] = outer_test
        prediction["outer_fold"] = outer_fold
        prediction["selected_strategy"] = selected
        prediction["ridge_decision_score"] = scores
        prediction["prediction_sep"] = (scores >= 0).astype(np.int8)
        predictions.append(prediction)
        print(
            f"Outer fold {outer_fold}/{args.folds}: selected {selected}; " + json.dumps(row)
        )

    inner_table = pd.DataFrame(inner_rows)
    outer_table = pd.DataFrame(outer_rows).sort_values("outer_fold")
    metrics = ["tss", "hss", "average_precision", "roc_auc", "precision", "recall", "f1"]
    summary = {
        "experiment": "random_shapelet_imbalance_nested_cv",
        "outer_folds": args.folds,
        "inner_folds": args.inner_folds,
        "seed": args.seed,
        "selection_metric": "mean inner-fold HSS; ties: TSS then AP",
        "selected_strategy_per_outer_fold": outer_table["selected_strategy"].tolist(),
        "outer_test_mean": outer_table[metrics].mean().to_dict(),
        "outer_test_standard_deviation": outer_table[metrics].std(ddof=1).to_dict(),
        "protocol": {
            "input": "24 h log10 proton flux and log10 XRS-B",
            "strategies": args.strategies,
            "gaussian_sigma_log10_flux": args.gaussian_sigma,
            "shapelets": args.shapelets,
            "lengths_steps": args.lengths,
            "classifier": "StandardScaler + RidgeClassifierCV",
            "smote": "standardized shapelet features only; training fold only",
            "outer_test_use": "one final evaluation after inner-fold strategy selection",
        },
    }
    inner_table.to_csv(output / "inner_imbalance_metrics.csv", index=False)
    outer_table.to_csv(output / "outer_test_metrics.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(output / "oof_predictions.csv", index=False)
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (output / "configuration.json").write_text(json.dumps(vars(args), default=str, indent=2), encoding="utf-8")

    print("\nNested-CV outer-test mean +/- standard deviation:")
    print(pd.DataFrame({"mean": outer_table[metrics].mean(), "std": outer_table[metrics].std(ddof=1)}).round(4).to_string())
    print("\nSelected strategy per outer fold:")
    print(outer_table[["outer_fold", "selected_strategy"]].to_string(index=False))


if __name__ == "__main__":
    main()
