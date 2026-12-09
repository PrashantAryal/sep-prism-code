#!/usr/bin/env python3
"""Development-CV, final fitting, persistence, and one final-holdout test.

This runner evaluates frozen log10 PF/XRS model families on development data
only, then fits each model on all development rows and scores the
random-stratified final-test rows exactly once. The history may be 6, 12, or
24 hours; the forecast target is always SEP onset in the following 24 hours.
The split manifest must be created separately by
``create_final_holdout_split.py`` and never changed.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from aeon.classification.interval_based import TimeSeriesForestClassifier
from aeon.transformations.collection.convolution_based import MiniRocket
from numba import set_num_threads
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegressionCV, RidgeClassifierCV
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

from run_experiments import SAMPLES_PER_DAY, confusion_rates, make_raw_features, read_windows, undersample_training
from run_random_shapelet_cv import sample_shapelets, transform_all_cases
from run_raw_input_baselines_cv import window_statistics


MODEL_NAMES = (
    "random_forest",
    "logistic_regression",
    "tsf",
    "random_shapelets",
    "random_shapelets_logistic",
    "minirocket",
)


def positive_int(value: str) -> int:
    integer = int(value)
    if integer < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return integer


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--split-dir", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--run-name", default="final_holdout_models")
    parser.add_argument("--label-column", default="Future_OSEP_label")
    parser.add_argument(
        "--history-hours", type=int, choices=[6, 12, 24], default=24,
        help="Most recent input history per channel; the forecast target remains the next 24 hours.",
    )
    parser.add_argument("--models", nargs="+", choices=MODEL_NAMES, default=list(MODEL_NAMES))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--development-folds", type=positive_int, default=5)
    parser.add_argument("--negative-per-positive", type=positive_int, default=5)
    parser.add_argument("--rf-trees", type=positive_int, default=800)
    parser.add_argument("--tsf-trees", type=positive_int, default=200)
    parser.add_argument("--shapelets", type=positive_int, default=300)
    parser.add_argument("--lengths", type=positive_int, nargs="+", default=[9, 18, 36])
    parser.add_argument("--minirocket-kernels", type=positive_int, default=10_000)
    parser.add_argument("--max-dilations-per-kernel", type=positive_int, default=32)
    parser.add_argument(
        "--skip-final-test",
        action="store_true",
        help=(
            "Run development CV only. Use this while comparing candidate "
            "models so the locked final-test partition is not consulted."
        ),
    )
    return parser.parse_args()


def read_split(manifest_path: Path, windows: pd.DataFrame, label_column: str) -> tuple[np.ndarray, np.ndarray]:
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing split manifest: {manifest_path}")
    manifest = pd.read_csv(manifest_path)
    required = {"source_window_row", "dataset_role", "window_begin", "window_end", label_column}
    missing = required.difference(manifest.columns)
    if missing:
        raise ValueError(f"Split manifest missing columns: {sorted(missing)}")
    if len(manifest) != len(windows):
        raise ValueError("Split manifest row count differs from the loaded dataset.")
    manifest = manifest.sort_values("source_window_row").reset_index(drop=True)
    if not np.array_equal(manifest["source_window_row"].to_numpy(), np.arange(len(windows))):
        raise ValueError("Split manifest source_window_row values do not match the dataset.")
    expected = windows[["window_begin", "window_end", label_column]].copy().astype(str)
    observed = manifest[["window_begin", "window_end", label_column]].copy().astype(str)
    if not expected.equals(observed):
        raise ValueError("Split manifest belongs to a different ordered dataset.")
    development = np.flatnonzero(manifest["dataset_role"].to_numpy() == "development")
    final_test = np.flatnonzero(manifest["dataset_role"].to_numpy() == "final_test")
    if len(development) == 0 or len(final_test) == 0:
        raise ValueError("Split manifest must contain both development and final_test rows.")
    return development, final_test


def score_metrics(y_true: np.ndarray, score: np.ndarray, probability: bool) -> dict[str, float | int]:
    threshold = 0.5 if probability else 0.0
    predicted = (score >= threshold).astype(np.int8)
    result = confusion_rates(y_true, predicted)
    result.update(
        {
            "threshold": threshold,
            "roc_auc": float(roc_auc_score(y_true, score)),
            "average_precision": float(average_precision_score(y_true, score)),
            "precision": float(precision_score(y_true, predicted, zero_division=0)),
            "recall": float(recall_score(y_true, predicted, zero_division=0)),
            "f1": float(f1_score(y_true, predicted, zero_division=0)),
            "accuracy": float(accuracy_score(y_true, predicted)),
            "balanced_accuracy": float(balanced_accuracy_score(y_true, predicted)),
            "brier_score": float(brier_score_loss(y_true, score)) if probability else np.nan,
        }
    )
    return result


def select_history(flat: np.ndarray, history_steps: int) -> np.ndarray:
    """Retain the most recent history_steps from each original 24-hour channel."""
    if flat.ndim != 2 or flat.shape[1] != 2 * SAMPLES_PER_DAY:
        raise ValueError(f"Expected flattened two-channel 24-hour data; got shape {flat.shape}.")
    proton = flat[:, SAMPLES_PER_DAY - history_steps:SAMPLES_PER_DAY]
    xrs = flat[:, 2 * SAMPLES_PER_DAY - history_steps:2 * SAMPLES_PER_DAY]
    return np.concatenate([proton, xrs], axis=1).astype(np.float32, copy=False)


def as_channels(flat: np.ndarray) -> np.ndarray:
    if flat.ndim != 2 or flat.shape[1] % 2:
        raise ValueError(f"Expected flattened data with two equal channels; got shape {flat.shape}.")
    timepoints = flat.shape[1] // 2
    return np.stack([flat[:, :timepoints], flat[:, timepoints:]], axis=1).astype(np.float32)


def fit_model(
    name: str, raw_x: np.ndarray, y: np.ndarray, train_index: np.ndarray, args: argparse.Namespace, seed: int
) -> dict:
    """Fit one model using only an undersampled development/training partition."""
    if name in {"random_forest", "logistic_regression"}:
        stats, names = window_statistics(raw_x, ["minimum", "mean", "maximum"], include_slope=False)
        imputer = SimpleImputer(strategy="median", keep_empty_features=True)
        x_train = imputer.fit_transform(stats[train_index]).astype(np.float32)
        if name == "random_forest":
            classifier = RandomForestClassifier(
                n_estimators=args.rf_trees,
                max_features="sqrt",
                class_weight=None,
                random_state=seed,
                n_jobs=args.n_jobs,
            )
            classifier.fit(x_train, y[train_index])
            return {"name": name, "score_kind": "probability", "imputer": imputer, "classifier": classifier, "feature_names": names}
        scaler = StandardScaler()
        x_train = scaler.fit_transform(x_train)
        classifier = LogisticRegressionCV(
            Cs=10, cv=5, solver="lbfgs", scoring="average_precision", max_iter=5000,
            n_jobs=args.n_jobs, random_state=seed,
        )
        classifier.fit(x_train, y[train_index])
        return {"name": name, "score_kind": "probability", "imputer": imputer, "scaler": scaler, "classifier": classifier, "feature_names": names}

    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    filled = imputer.fit_transform(raw_x[train_index]).astype(np.float32)
    x_train = as_channels(filled)
    if name == "tsf":
        classifier = TimeSeriesForestClassifier(
            n_estimators=args.tsf_trees,
            n_intervals="sqrt",
            random_state=seed,
            n_jobs=args.n_jobs,
        )
        classifier.fit(x_train, y[train_index])
        return {"name": name, "score_kind": "probability", "imputer": imputer, "classifier": classifier}

    if name == "minirocket":
        transform = MiniRocket(
            n_kernels=args.minirocket_kernels,
            max_dilations_per_kernel=args.max_dilations_per_kernel,
            n_jobs=args.n_jobs,
            random_state=seed,
        )
        features = transform.fit_transform(x_train)
        scaler = StandardScaler(with_mean=False)
        features = scaler.fit_transform(features)
        classifier = RidgeClassifierCV(alphas=np.logspace(-3, 3, 10))
        classifier.fit(features, y[train_index])
        return {"name": name, "score_kind": "decision", "imputer": imputer, "transform": transform, "scaler": scaler, "classifier": classifier}

    if name in {"random_shapelets", "random_shapelets_logistic"}:
        train_y = y[train_index]
        rng = np.random.default_rng(seed)
        shapelets, provenance = sample_shapelets(
            x=x_train,
            y=train_y,
            train_index=np.arange(len(train_index)),
            count=args.shapelets,
            lengths=args.lengths,
            channel_indices=(0, 1),
            variant_assignment="historical_alternating",
            rng=rng,
            n_timepoints=x_train.shape[-1],
        )
        features = transform_all_cases(x_train, shapelets)
        scaler = StandardScaler()
        features = scaler.fit_transform(features)
        if name == "random_shapelets":
            classifier = RidgeClassifierCV(alphas=np.logspace(-3, 3, 10))
            score_kind = "decision"
        else:
            classifier = LogisticRegressionCV(
                Cs=10,
                cv=5,
                solver="lbfgs",
                scoring="average_precision",
                max_iter=5000,
                n_jobs=args.n_jobs,
                random_state=seed,
            )
            score_kind = "probability"
        classifier.fit(features, train_y)
        return {
            "name": name, "score_kind": score_kind, "imputer": imputer,
            "shapelets": shapelets, "shapelet_provenance": provenance,
            "scaler": scaler, "classifier": classifier,
        }

    raise ValueError(f"Unknown model: {name}")


def model_scores(bundle: dict, raw_x: np.ndarray) -> np.ndarray:
    name = bundle["name"]
    if name in {"random_forest", "logistic_regression"}:
        stats, _ = window_statistics(raw_x, ["minimum", "mean", "maximum"], include_slope=False)
        features = bundle["imputer"].transform(stats).astype(np.float32)
        if name == "logistic_regression":
            features = bundle["scaler"].transform(features)
        classes = bundle["classifier"].classes_
        sep_column = int(np.flatnonzero(classes == 1)[0])
        return bundle["classifier"].predict_proba(features)[:, sep_column]

    flat = bundle["imputer"].transform(raw_x).astype(np.float32)
    x = as_channels(flat)
    if name == "tsf":
        classes = bundle["classifier"].classes_
        sep_column = int(np.flatnonzero(classes == 1)[0])
        return bundle["classifier"].predict_proba(x)[:, sep_column]
    if name == "minirocket":
        features = bundle["scaler"].transform(bundle["transform"].transform(x))
        return bundle["classifier"].decision_function(features)
    if name in {"random_shapelets", "random_shapelets_logistic"}:
        features = transform_all_cases(x, bundle["shapelets"])
        features = bundle["scaler"].transform(features)
        if bundle["score_kind"] == "probability":
            classes = bundle["classifier"].classes_
            sep_column = int(np.flatnonzero(classes == 1)[0])
            return bundle["classifier"].predict_proba(features)[:, sep_column]
        return bundle["classifier"].decision_function(features)
    raise ValueError(f"Unknown model: {name}")


def main(args: argparse.Namespace | None = None) -> None:
    """Run the experiment from the CLI or directly from a notebook."""
    if args is None:
        args = arguments()
    args.data_root = args.data_root.expanduser().resolve()
    args.split_dir = args.split_dir.expanduser().resolve()
    args.results_dir = args.results_dir.expanduser().resolve()
    output = args.results_dir / args.run_name
    output.mkdir(parents=True, exist_ok=True)
    model_dir = output / "saved_models"
    model_dir.mkdir(exist_ok=True)
    set_num_threads(os.cpu_count() if args.n_jobs == -1 else args.n_jobs)

    windows = read_windows(args.data_root)
    if args.label_column not in windows.columns:
        raise ValueError(f"Missing label column: {args.label_column}")
    y = pd.to_numeric(windows[args.label_column], errors="raise").to_numpy(dtype=np.int8)
    if not np.isin(y, [0, 1]).all():
        raise ValueError(f"{args.label_column} must contain only binary 0/1 values.")
    development, final_test = read_split(args.split_dir / "split_manifest.csv", windows, args.label_column)
    raw_x_full, _ = make_raw_features(args.data_root, windows)
    history_steps = args.history_hours * 12
    raw_x = select_history(raw_x_full, history_steps)

    # Development-only CV: used to document expected performance; final_test
    # rows are never entered into this splitter or any fitted object.
    splitter = StratifiedKFold(n_splits=args.development_folds, shuffle=True, random_state=args.seed)
    dev_rows: list[dict] = []
    oof_rows: list[pd.DataFrame] = []
    for fold, (relative_train, relative_validation) in enumerate(splitter.split(development, y[development]), start=1):
        outer_train = development[relative_train]
        validation = development[relative_validation]
        sampled_train = undersample_training(outer_train, y, args.negative_per_positive, args.seed + fold)
        for number, name in enumerate(args.models):
            bundle = fit_model(name, raw_x, y, sampled_train, args, args.seed + fold * 100 + number)
            score = model_scores(bundle, raw_x[validation])
            row = score_metrics(y[validation], score, bundle["score_kind"] == "probability")
            row.update({
                "model": name, "fold": fold, "stage": "development_cv",
                "train_rows_after_undersampling": len(sampled_train),
                "train_sep": int(y[sampled_train].sum()),
                "train_nsep": int((y[sampled_train] == 0).sum()),
                "validation_sep": int(y[validation].sum()),
            })
            dev_rows.append(row)
            prediction = windows.loc[validation, ["window_begin", "window_end", args.label_column]].copy()
            prediction = prediction.rename(columns={args.label_column: "target_label"})
            prediction["source_window_row"] = validation
            prediction["fold"] = fold
            prediction["model"] = name
            prediction["score"] = score
            prediction["prediction_sep"] = (score >= row["threshold"]).astype(np.int8)
            oof_rows.append(prediction)
            print(f"development CV {name}, fold {fold}/{args.development_folds}: " + json.dumps(row, default=float))

    # A single final fit per model, then exactly one untouched-final-test score.
    # Candidate comparisons should instead use --skip-final-test.
    final_rows: list[dict] = []
    training_rows: list[dict] = []
    final_predictions: list[pd.DataFrame] = []
    if not args.skip_final_test:
        final_train = undersample_training(development, y, args.negative_per_positive, args.seed + 10_000)
        for number, name in enumerate(args.models):
            bundle = fit_model(name, raw_x, y, final_train, args, args.seed + 20_000 + number)
            # Keep the original full-data row for each mined real shapelet.  It
            # lets Notebook 06 show where a deployed shapelet came from.
            if name in {"random_shapelets", "random_shapelets_logistic"}:
                provenance = bundle["shapelet_provenance"].copy()
                provenance["source_window_row"] = final_train[
                    provenance["source_row"].to_numpy(dtype=int)
                ]
                bundle["shapelet_provenance"] = provenance
            joblib.dump(bundle, model_dir / f"{name}_final.joblib")
            if name in {"random_shapelets", "random_shapelets_logistic"}:
                bundle["shapelet_provenance"].to_csv(
                    output / f"final_training_{name}.csv", index=False
                )

            train_score = model_scores(bundle, raw_x[final_train])
            train_row = score_metrics(y[final_train], train_score, bundle["score_kind"] == "probability")
            train_row.update({"model": name, "stage": "resubstitution_training_diagnostic", "n_cases": len(final_train)})
            training_rows.append(train_row)

            test_score = model_scores(bundle, raw_x[final_test])
            test_row = score_metrics(y[final_test], test_score, bundle["score_kind"] == "probability")
            test_row.update({"model": name, "stage": "final_test", "n_cases": len(final_test), "test_sep": int(y[final_test].sum())})
            final_rows.append(test_row)
            prediction = windows.loc[final_test, ["window_begin", "window_end", args.label_column]].copy()
            prediction = prediction.rename(columns={args.label_column: "target_label"})
            prediction["source_window_row"] = final_test
            prediction["model"] = name
            prediction["score"] = test_score
            prediction["prediction_sep"] = (test_score >= test_row["threshold"]).astype(np.int8)
            final_predictions.append(prediction)
            print(f"final test {name}: " + json.dumps(test_row, default=float))

    metric_columns = ["tss", "hss", "average_precision", "roc_auc", "precision", "recall", "f1"]
    development_table = pd.DataFrame(dev_rows).sort_values(["model", "fold"])
    development_summary = development_table.groupby("model")[metric_columns].agg(["mean", "std"])
    development_table.to_csv(output / "development_cv_fold_metrics.csv", index=False)
    development_summary.to_csv(output / "development_cv_summary.csv")
    if training_rows:
        pd.DataFrame(training_rows).to_csv(output / "training_diagnostic_metrics.csv", index=False)
    if final_rows:
        pd.DataFrame(final_rows).sort_values("model").to_csv(output / "final_test_metrics.csv", index=False)
    pd.concat(oof_rows, ignore_index=True).to_csv(output / "development_oof_predictions.csv", index=False)
    if final_predictions:
        pd.concat(final_predictions, ignore_index=True).to_csv(output / "final_test_predictions.csv", index=False)

    protocol = {
        "input": (
            f"previous {args.history_hours} hours: log10 proton flux and log10 XRS-B "
            "sampled every five minutes"
        ),
        "forecast_target": "SEP onset in next 24 hours",
        "development_final_test_split": (
            f"fixed random-stratified {100 * len(development) / len(windows):.0f}% development / "
            f"{100 * len(final_test) / len(windows):.0f}% final test from split_manifest.csv"
        ),
        "training_imbalance": f"undersampling SEP:NSEP = 1:{args.negative_per_positive}, training partitions only",
        "final_test_rule": "final-test rows are untouched during development CV, fitting, imputation, scaling, shapelet mining, transform fitting, and threshold selection",
        "final_test_scored": not args.skip_final_test,
        "thresholds": "0.5 for probabilistic RF/LR/TSF; 0.0 for Ridge decision-score models",
        "models": args.models,
    }
    (output / "configuration.json").write_text(json.dumps(vars(args), default=str, indent=2), encoding="utf-8")
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    print("\nDevelopment-CV mean +/- standard deviation:")
    print(development_summary.round(4).to_string())
    if final_rows:
        print("\nFinal independent-test metrics:")
        print(pd.DataFrame(final_rows).set_index("model")[metric_columns].round(4).to_string())
    else:
        print("\nFinal test was not accessed (--skip-final-test).")


if __name__ == "__main__":
    main()
