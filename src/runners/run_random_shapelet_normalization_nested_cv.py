#!/usr/bin/env python3
"""Nested-CV normalization selection for the Random Shapelets + Ridge model.

The outer test fold is never used to choose among the input normalizations.
Within each outer-training fold, an inner stratified CV compares the supplied
normalizations by mean HSS (then TSS, then AP).  The selected normalization is
refit on the complete outer-training fold and evaluated once on its untouched
outer-test fold.

The underlying inputs returned by ``make_raw_features`` are already log10
proton flux and log10 XRS-B.  ``log10`` therefore preserves that physical
representation.  The other variants deliberately normalize each channel in
each individual history window, testing shape-only representations.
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
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from run_experiments import SAMPLES_PER_DAY, confusion_rates, development_only, make_raw_features, read_windows, undersample_training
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
    parser.add_argument("--run-name", default="random_shapelet_normalization_nested_cv")
    parser.add_argument("--label-column", default="Future_OSEP_label")
    parser.add_argument("--split-manifest", type=Path, default=None, help="Optional locked split; use development rows only.")
    parser.add_argument("--history-hours", type=int, choices=(6, 12, 24), default=24)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--folds", type=positive_int, default=5, help="Outer folds.")
    parser.add_argument("--inner-folds", type=positive_int, default=3)
    parser.add_argument("--negative-per-positive", type=positive_int, default=5)
    parser.add_argument("--shapelets", type=positive_int, default=300)
    parser.add_argument("--lengths", type=positive_int, nargs="+", default=[9, 18, 36])
    parser.add_argument(
        "--normalizations",
        nargs="+",
        choices=("log10", "per_window_zscore", "per_window_minmax"),
        default=["log10", "per_window_zscore", "per_window_minmax"],
    )
    return parser.parse_args()


def as_channels(flat: np.ndarray, n_timepoints: int) -> np.ndarray:
    """Convert imputed [PF 288, XRS 288] inputs to [case, channel, time]."""
    return np.stack(
        [flat[:, :n_timepoints], flat[:, n_timepoints:]], axis=1
    ).astype(np.float32)


def normalise_windows(x: np.ndarray, name: str) -> np.ndarray:
    """Apply a candidate representation independently to each case/channel."""
    if name == "log10":
        return x.astype(np.float32, copy=True)

    minimum = x.min(axis=2, keepdims=True)
    maximum = x.max(axis=2, keepdims=True)
    if name == "per_window_minmax":
        denominator = maximum - minimum
        return np.divide(
            x - minimum,
            denominator,
            out=np.zeros_like(x, dtype=np.float32),
            where=denominator > 1e-8,
        ).astype(np.float32)

    if name == "per_window_zscore":
        mean = x.mean(axis=2, keepdims=True)
        standard_deviation = x.std(axis=2, keepdims=True)
        return np.divide(
            x - mean,
            standard_deviation,
            out=np.zeros_like(x, dtype=np.float32),
            where=standard_deviation > 1e-8,
        ).astype(np.float32)

    raise ValueError(f"Unknown normalization: {name}")


def fit_and_score(
    raw_flat: np.ndarray,
    y: np.ndarray,
    train_index: np.ndarray,
    score_index: np.ndarray,
    normalization: str,
    args: argparse.Namespace,
    random_seed: int,
) -> tuple[np.ndarray, dict[str, float | int]]:
    """Fit only on train_index and return decision scores for score_index."""
    sampled_train = undersample_training(
        train_index, y, args.negative_per_positive, random_seed
    )
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    imputer.fit(raw_flat[sampled_train])
    n_timepoints = args.history_hours * 12
    x = normalise_windows(as_channels(imputer.transform(raw_flat), n_timepoints), normalization)

    rng = np.random.default_rng(random_seed)
    shapelets, _ = sample_shapelets(
        x=x,
        y=y,
        train_index=sampled_train,
        count=args.shapelets,
        lengths=args.lengths,
        channel_indices=(0, 1),
        variant_assignment="historical_alternating",
        rng=rng,
        n_timepoints=n_timepoints,
    )
    features = transform_all_cases(x, shapelets)
    scaler = StandardScaler()
    x_train = scaler.fit_transform(features[sampled_train])
    x_score = scaler.transform(features[score_index])
    classifier = RidgeClassifierCV(alphas=np.logspace(-3, 3, 10))
    classifier.fit(x_train, y[sampled_train])
    scores = classifier.decision_function(x_score)
    return scores, {
        "train_rows_after_undersampling": int(len(sampled_train)),
        "ridge_alpha": float(classifier.alpha_),
    }


def inner_screen(
    raw_flat: np.ndarray,
    y: np.ndarray,
    outer_train: np.ndarray,
    outer_fold: int,
    args: argparse.Namespace,
) -> tuple[str, list[dict[str, object]]]:
    """Choose one normalization without accessing the corresponding outer test fold."""
    splitter = StratifiedKFold(
        n_splits=args.inner_folds, shuffle=True, random_state=args.seed + 10_000 + outer_fold
    )
    records: list[dict[str, object]] = []
    for normalization_number, normalization in enumerate(args.normalizations):
        scores_by_case: list[tuple[np.ndarray, np.ndarray]] = []
        for inner_fold, (relative_train, relative_validation) in enumerate(
            splitter.split(outer_train, y[outer_train]), start=1
        ):
            inner_train = outer_train[relative_train]
            inner_validation = outer_train[relative_validation]
            seed = args.seed + outer_fold * 1_000 + normalization_number * 100 + inner_fold
            scores, metadata = fit_and_score(
                raw_flat, y, inner_train, inner_validation, normalization, args, seed
            )
            metrics = score_metrics(y[inner_validation], scores)
            records.append(
                {
                    "outer_fold": outer_fold,
                    "normalization": normalization,
                    "inner_fold": inner_fold,
                    **metadata,
                    **metrics,
                }
            )
            scores_by_case.append((inner_validation, scores))

    inner = pd.DataFrame(records)
    ranking = (
        inner.groupby("normalization", as_index=False)[["hss", "tss", "average_precision"]]
        .mean()
        .sort_values(["hss", "tss", "average_precision"], ascending=False, kind="stable")
    )
    return str(ranking.iloc[0]["normalization"]), records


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

    outer_splitter = StratifiedKFold(
        n_splits=args.folds, shuffle=True, random_state=args.seed
    )
    inner_rows: list[dict[str, object]] = []
    outer_rows: list[dict[str, object]] = []
    predictions: list[pd.DataFrame] = []

    for outer_fold, (outer_train, outer_test) in enumerate(
        outer_splitter.split(raw_flat, y), start=1
    ):
        selected, rows = inner_screen(raw_flat, y, outer_train, outer_fold, args)
        inner_rows.extend(rows)

        scores, metadata = fit_and_score(
            raw_flat,
            y,
            outer_train,
            outer_test,
            selected,
            args,
            args.seed + outer_fold,
        )
        metrics = score_metrics(y[outer_test], scores)
        row: dict[str, object] = {
            "outer_fold": outer_fold,
            "selected_normalization": selected,
            "test_sep": int(y[outer_test].sum()),
            **metadata,
            **metrics,
        }
        outer_rows.append(row)
        prediction = windows.loc[
            outer_test, ["window_begin", "window_end", args.label_column]
        ].rename(columns={args.label_column: "target_label"})
        prediction["source_window_row"] = outer_test
        prediction["outer_fold"] = outer_fold
        prediction["selected_normalization"] = selected
        prediction["ridge_decision_score"] = scores
        prediction["prediction_sep"] = (scores >= 0).astype(np.int8)
        predictions.append(prediction)
        print(
            f"Outer fold {outer_fold}/{args.folds}: selected {selected}; "
            + json.dumps(row)
        )

    inner_table = pd.DataFrame(inner_rows)
    outer_table = pd.DataFrame(outer_rows).sort_values("outer_fold")
    metrics = ["tss", "hss", "average_precision", "roc_auc", "precision", "recall", "f1"]
    summary = {
        "experiment": "random_shapelet_normalization_nested_cv",
        "outer_folds": args.folds,
        "inner_folds": args.inner_folds,
        "seed": args.seed,
        "selection_metric": "mean inner-fold HSS; ties: TSS then AP",
        "selected_normalization_per_outer_fold": outer_table[
            "selected_normalization"
        ].tolist(),
        "outer_test_mean": outer_table[metrics].mean().to_dict(),
        "outer_test_standard_deviation": outer_table[metrics].std(ddof=1).to_dict(),
        "protocol": {
            "input": "24 h of log10 proton flux and log10 XRS-B",
            "normalization_candidates": args.normalizations,
            "training_undersampling": f"1 SEP : {args.negative_per_positive} NSEP",
            "shapelets": args.shapelets,
            "lengths_steps": args.lengths,
            "classifier": "StandardScaler + RidgeClassifierCV",
            "outer_test_use": "one final evaluation after inner-fold normalization selection",
        },
    }
    inner_table.to_csv(output / "inner_normalization_metrics.csv", index=False)
    outer_table.to_csv(output / "outer_test_metrics.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(output / "oof_predictions.csv", index=False)
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (output / "configuration.json").write_text(
        json.dumps(vars(args), default=str, indent=2), encoding="utf-8"
    )

    print("\nNested-CV outer-test mean +/- standard deviation:")
    print(
        pd.DataFrame(
            {"mean": outer_table[metrics].mean(), "std": outer_table[metrics].std(ddof=1)}
        ).round(4).to_string()
    )
    print("\nSelected normalization per outer fold:")
    print(outer_table[["outer_fold", "selected_normalization"]].to_string(index=False))


if __name__ == "__main__":
    main()
