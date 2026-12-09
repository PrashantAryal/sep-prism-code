#!/usr/bin/env python3
"""Frozen Mantis-8M experiment for SEP-PRISM.

The locked final-test rows are read only to validate the manifest and are
excluded from every development-CV operation. Final-test scoring is disabled
by default and requires the explicit --run-final-test flag after the head and
input configuration are frozen. In that opt-in mode, the final-test rows are
used only for the final frozen-model inference step.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as functional
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeClassifierCV
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from run_experiments import SAMPLES_PER_DAY, make_raw_features, read_windows, undersample_training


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
    parser.add_argument("--run-name", default="mantis_ridge_development_cv")
    parser.add_argument("--label-column", default="Future_OSEP_label")
    parser.add_argument("--history-hours", choices=(6, 12, 24), type=int, default=24)
    parser.add_argument("--folds", type=positive_int, default=5)
    parser.add_argument("--negative-per-positive", type=positive_int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda", help="Mantis device, for example cuda or cpu.")
    parser.add_argument("--checkpoint", default="paris-noah/Mantis-8M")
    parser.add_argument("--encoder-init", choices=("pretrained", "random"), default="pretrained",
                        help="Use pretrained Mantis weights or a matched frozen random-weight encoder ablation.")
    parser.add_argument("--encoder-seed", type=int, default=None,
                        help="Random-weight encoder seed. Defaults to --seed; does not alter CV folds when set.")
    parser.add_argument("--run-final-test", action="store_true",
                        help="After development CV, refit the selected frozen-embedding head using development rows only and score final_test once.")
    parser.add_argument("--head", choices=("ridge", "random_forest", "mlp", "layernorm_linear"), default="ridge",
                        help="Classifier fitted on frozen Mantis embeddings.")
    parser.add_argument("--rf-trees", type=positive_int, default=500,
                        help="Trees for the paper-aligned frozen-embedding Random Forest probe.")
    parser.add_argument("--rf-n-jobs", type=int, default=-1)
    parser.add_argument("--mlp-hidden-units", type=positive_int, default=128)
    parser.add_argument("--mlp-dropout", type=float, default=0.20)
    parser.add_argument("--mlp-learning-rate", type=float, default=1e-3)
    parser.add_argument("--mlp-weight-decay", type=float, default=1e-2)
    parser.add_argument("--mlp-batch-size", type=positive_int, default=64)
    parser.add_argument("--mlp-max-epochs", type=positive_int, default=80)
    parser.add_argument("--mlp-patience", type=positive_int, default=10)
    return parser.parse_args()


def read_split_rows(manifest_path: Path, windows: pd.DataFrame, label_column: str) -> tuple[np.ndarray, np.ndarray]:
    manifest = pd.read_csv(manifest_path)
    needed = {"source_window_row", "dataset_role", "window_begin", "window_end", label_column}
    missing = needed.difference(manifest.columns)
    if missing:
        raise ValueError(f"Split manifest missing columns: {sorted(missing)}")
    manifest = manifest.sort_values("source_window_row").reset_index(drop=True)
    if len(manifest) != len(windows) or not np.array_equal(manifest.source_window_row.to_numpy(), np.arange(len(windows))):
        raise ValueError("Split manifest does not match the ordered window dataset.")
    expected = windows[["window_begin", "window_end", label_column]].astype(str).reset_index(drop=True)
    observed = manifest[["window_begin", "window_end", label_column]].astype(str).reset_index(drop=True)
    if not expected.equals(observed):
        raise ValueError("Split manifest belongs to a different dataset.")
    development = np.flatnonzero(manifest.dataset_role.to_numpy() == "development")
    final_test = np.flatnonzero(manifest.dataset_role.to_numpy() == "final_test")
    if not len(development) or not len(final_test):
        raise ValueError("Manifest must contain development and final_test rows.")
    return development, final_test


def select_history(flat: np.ndarray, history_hours: int) -> np.ndarray:
    steps = history_hours * 12
    proton = flat[:, SAMPLES_PER_DAY - steps:SAMPLES_PER_DAY]
    xrsb = flat[:, 2 * SAMPLES_PER_DAY - steps:2 * SAMPLES_PER_DAY]
    return np.concatenate([proton, xrsb], axis=1).astype(np.float32, copy=False)


def as_channels(flat: np.ndarray) -> np.ndarray:
    steps = flat.shape[1] // 2
    return np.stack([flat[:, :steps], flat[:, steps:]], axis=1).astype(np.float32, copy=False)


def resize_to_512(channels: np.ndarray) -> np.ndarray:
    """Linearly resize each PF/XRS-B channel to Mantis's pretrained length."""
    with torch.no_grad():
        tensor = torch.as_tensor(channels, dtype=torch.float32)
        resized = functional.interpolate(tensor, size=512, mode="linear", align_corners=False)
    return resized.cpu().numpy()


def load_mantis(
    device: str, checkpoint: str, encoder_init: str, encoder_seed: int,
):
    """Support both Mantis 1.1 naming and the installed legacy Mantis8M name."""
    from mantis.trainer import MantisTrainer

    try:
        from mantis.architecture import MantisV1 as MantisBackbone
    except ImportError:
        from mantis.architecture import Mantis8M as MantisBackbone

    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("--device cuda was requested but CUDA is unavailable. Use --device cpu instead.")
    torch.manual_seed(encoder_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(encoder_seed)
    network = MantisBackbone(device=device)
    if encoder_init == "pretrained":
        network = network.from_pretrained(checkpoint)
    return MantisTrainer(device=device, network=network)


def confusion_metrics(y_true: np.ndarray, score: np.ndarray) -> dict[str, float | int]:
    prediction = (score >= 0.0).astype(np.int8)
    tp = int(np.sum((y_true == 1) & (prediction == 1)))
    tn = int(np.sum((y_true == 0) & (prediction == 0)))
    fp = int(np.sum((y_true == 0) & (prediction == 1)))
    fn = int(np.sum((y_true == 1) & (prediction == 0)))
    pod = tp / (tp + fn) if tp + fn else np.nan
    fpr = fp / (fp + tn) if fp + tn else np.nan
    precision = precision_score(y_true, prediction, zero_division=0)
    return {
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "pod": pod, "fpr": fpr,
        "far": fp / (tp + fp) if tp + fp else np.nan,
        "tss": pod - fpr,
        "hss": (2 * (tp * tn - fn * fp) / ((tp + fn) * (fn + tn) + (tp + fp) * (fp + tn)))
        if ((tp + fn) * (fn + tn) + (tp + fp) * (fp + tn)) else np.nan,
        "threshold_decision_score": 0.0,
        "roc_auc": float(roc_auc_score(y_true, score)),
        "average_precision": float(average_precision_score(y_true, score)),
        "precision": float(precision),
        "recall": float(recall_score(y_true, prediction, zero_division=0)),
        "f1": float(f1_score(y_true, prediction, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, prediction)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, prediction)),
    }


class MantisMLP(nn.Module):
    """Small nonlinear head for fixed Mantis features, not a Mantis fine-tune."""

    def __init__(self, input_features: int, hidden_units: int, dropout: float):
        super().__init__()
        self.layers = nn.Sequential(
            nn.BatchNorm1d(input_features),
            nn.Linear(input_features, hidden_units),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_units, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x).squeeze(1)


class MantisLayerNormLinear(nn.Module):
    """Mantis paper's frozen-encoder supervised head: LayerNorm followed by logits."""

    def __init__(self, input_features: int):
        super().__init__()
        self.layers = nn.Sequential(nn.LayerNorm(input_features), nn.Linear(input_features, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x).squeeze(1)


def fit_neural_head(
    train_x: np.ndarray,
    train_y: np.ndarray,
    validation_x: np.ndarray,
    args: argparse.Namespace,
    fold: int,
) -> tuple[np.ndarray, int, float]:
    """Fit a frozen-embedding neural head with a stratified inner early-stop split."""
    from sklearn.model_selection import train_test_split

    if not 0.0 <= args.mlp_dropout < 1.0:
        raise ValueError("--mlp-dropout must be in [0, 1).")
    torch.manual_seed(args.seed + fold)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed + fold)
    fit_indices, early_stop_indices = train_test_split(
        np.arange(len(train_y)), test_size=0.10, stratify=train_y, random_state=args.seed + fold,
    )
    device = torch.device(args.device)
    model = (
        MantisMLP(train_x.shape[1], args.mlp_hidden_units, args.mlp_dropout)
        if args.head == "mlp" else MantisLayerNormLinear(train_x.shape[1])
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.mlp_learning_rate, weight_decay=args.mlp_weight_decay,
    )
    loss_function = nn.BCEWithLogitsLoss()
    fit_x = torch.as_tensor(train_x[fit_indices], dtype=torch.float32, device=device)
    fit_y = torch.as_tensor(train_y[fit_indices], dtype=torch.float32, device=device)
    early_x = torch.as_tensor(train_x[early_stop_indices], dtype=torch.float32, device=device)
    early_y = train_y[early_stop_indices]
    best_state: dict[str, torch.Tensor] | None = None
    best_ap = -np.inf
    best_epoch = 0
    stale_epochs = 0
    for epoch in range(1, args.mlp_max_epochs + 1):
        model.train()
        ordering = torch.randperm(len(fit_x), device=device)
        for start in range(0, len(ordering), args.mlp_batch_size):
            batch = ordering[start:start + args.mlp_batch_size]
            optimizer.zero_grad(set_to_none=True)
            loss = loss_function(model(fit_x[batch]), fit_y[batch])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            early_score = model(early_x).detach().cpu().numpy()
        ap = float(average_precision_score(early_y, early_score))
        if ap > best_ap + 1e-12:
            best_ap = ap
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= args.mlp_patience:
                break
    if best_state is None:
        raise RuntimeError("Neural head failed to produce an early-stopping checkpoint.")
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        score = model(torch.as_tensor(validation_x, dtype=torch.float32, device=device)).cpu().numpy()
    return score, best_epoch, best_ap


def main(args: argparse.Namespace | None = None) -> None:
    if args is None:
        args = arguments()
    args.data_root = args.data_root.expanduser().resolve()
    args.split_dir = args.split_dir.expanduser().resolve()
    args.results_dir = args.results_dir.expanduser().resolve()
    if args.encoder_seed is None:
        args.encoder_seed = args.seed
    if args.run_final_test and args.encoder_init != "pretrained":
        raise ValueError("A random-weight ablation is development-only; omit --run-final-test.")
    output = args.results_dir / args.run_name
    output.mkdir(parents=True, exist_ok=True)

    windows = read_windows(args.data_root)
    y = pd.to_numeric(windows[args.label_column], errors="raise").to_numpy(dtype=np.int8)
    if not np.isin(y, [0, 1]).all():
        raise ValueError(f"{args.label_column} must be binary 0/1.")
    development, final_test = read_split_rows(args.split_dir / "split_manifest.csv", windows, args.label_column)
    raw_full, _ = make_raw_features(args.data_root, windows)  # log10 PF and XRS-B
    raw_x = select_history(raw_full, args.history_hours)

    mantis = load_mantis(args.device, args.checkpoint, args.encoder_init, args.encoder_seed)
    splitter = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    rows: list[dict] = []
    predictions: list[pd.DataFrame] = []
    for fold, (relative_train, relative_validation) in enumerate(splitter.split(development, y[development]), start=1):
        real_train = development[relative_train]
        validation = development[relative_validation]
        sampled_train = undersample_training(real_train, y, args.negative_per_positive, args.seed + fold)

        # Fit preprocessing only on real outer-training windows, before sampling.
        imputer = SimpleImputer(strategy="median", keep_empty_features=True)
        imputer.fit(raw_x[real_train])
        fold_rows = np.concatenate([sampled_train, validation])
        encoded_input = resize_to_512(as_channels(imputer.transform(raw_x[fold_rows]).astype(np.float32)))
        embeddings = np.asarray(mantis.transform(encoded_input), dtype=np.float32)
        if embeddings.ndim != 2 or len(embeddings) != len(fold_rows):
            raise RuntimeError(f"Unexpected Mantis embedding shape: {embeddings.shape}")
        train_embeddings = embeddings[:len(sampled_train)]
        validation_embeddings = embeddings[len(sampled_train):]

        if args.head in {"ridge", "mlp"}:
            scaler = StandardScaler()
            train_embeddings = scaler.fit_transform(train_embeddings)
            validation_embeddings = scaler.transform(validation_embeddings)
        if args.head == "ridge":
            classifier = RidgeClassifierCV(alphas=np.logspace(-3, 3, 10))
            classifier.fit(train_embeddings, y[sampled_train])
            score = classifier.decision_function(validation_embeddings)
            head_details: dict[str, float | int | str] = {"classifier": "ridge"}
        elif args.head == "random_forest":
            classifier = RandomForestClassifier(
                n_estimators=args.rf_trees,
                random_state=args.seed + fold,
                n_jobs=args.rf_n_jobs,
            )
            classifier.fit(train_embeddings, y[sampled_train])
            probability = classifier.predict_proba(validation_embeddings)[:, 1]
            score = np.log(np.clip(probability, 1e-7, 1 - 1e-7) / np.clip(1 - probability, 1e-7, 1))
            head_details = {"classifier": "random_forest", "rf_trees": args.rf_trees}
        else:
            score, best_epoch, best_ap = fit_neural_head(
                train_embeddings, y[sampled_train], validation_embeddings, args, fold,
            )
            head_details = {
                "classifier": args.head,
                "head_best_epoch": best_epoch,
                "mlp_inner_validation_average_precision": best_ap,
            }
        result = confusion_metrics(y[validation], score)
        result.update({
            "fold": fold,
            "stage": "development_cv",
            "history_hours": args.history_hours,
            "embedding_features": int(embeddings.shape[1]),
            "real_train_rows": len(real_train),
            "train_rows_after_undersampling": len(sampled_train),
            "train_sep": int(y[sampled_train].sum()),
            "train_nsep": int((y[sampled_train] == 0).sum()),
            "validation_rows": len(validation),
            "validation_sep": int(y[validation].sum()),
        })
        result.update(head_details)
        rows.append(result)
        frame = windows.loc[validation, ["window_begin", "window_end", args.label_column]].copy()
        frame = frame.rename(columns={args.label_column: "target_label"})
        frame["source_window_row"] = validation
        frame["fold"] = fold
        frame["model"] = f"mantis8m_{args.encoder_init}_{args.head}"
        frame["score"] = score
        frame["prediction_sep"] = (score >= 0.0).astype(np.int8)
        predictions.append(frame)
        print(f"development CV fold {fold}/{args.folds}: " + json.dumps(result, default=float))

    metrics = ["tss", "hss", "average_precision", "roc_auc", "precision", "recall", "f1", "far"]
    fold_metrics = pd.DataFrame(rows)
    summary = fold_metrics[metrics].agg(["mean", "std"]).T
    fold_metrics.to_csv(output / "development_cv_fold_metrics.csv", index=False)
    summary.to_csv(output / "development_cv_summary.csv")
    pd.concat(predictions, ignore_index=True).to_csv(output / "development_oof_predictions.csv", index=False)
    final_result: dict[str, float | int | str] | None = None
    if args.run_final_test:
        # Fit all preprocessing and the classifier using development rows only.
        final_sampled_train = undersample_training(
            development, y, args.negative_per_positive, args.seed + 10_000,
        )
        final_imputer = SimpleImputer(strategy="median", keep_empty_features=True)
        final_imputer.fit(raw_x[development])
        final_rows = np.concatenate([final_sampled_train, final_test])
        final_encoded_input = resize_to_512(
            as_channels(final_imputer.transform(raw_x[final_rows]).astype(np.float32)),
        )
        final_embeddings = np.asarray(mantis.transform(final_encoded_input), dtype=np.float32)
        if final_embeddings.ndim != 2 or len(final_embeddings) != len(final_rows):
            raise RuntimeError(f"Unexpected final Mantis embedding shape: {final_embeddings.shape}")
        final_train_embeddings = final_embeddings[:len(final_sampled_train)]
        final_test_embeddings = final_embeddings[len(final_sampled_train):]
        if args.head in {"ridge", "mlp"}:
            final_scaler = StandardScaler()
            final_train_embeddings = final_scaler.fit_transform(final_train_embeddings)
            final_test_embeddings = final_scaler.transform(final_test_embeddings)
        if args.head == "ridge":
            final_classifier = RidgeClassifierCV(alphas=np.logspace(-3, 3, 10))
            final_classifier.fit(final_train_embeddings, y[final_sampled_train])
            final_score = final_classifier.decision_function(final_test_embeddings)
            final_head_details: dict[str, float | int | str] = {"classifier": "ridge"}
        elif args.head == "random_forest":
            final_classifier = RandomForestClassifier(
                n_estimators=args.rf_trees,
                random_state=args.seed + 10_000,
                n_jobs=args.rf_n_jobs,
            )
            final_classifier.fit(final_train_embeddings, y[final_sampled_train])
            probability = final_classifier.predict_proba(final_test_embeddings)[:, 1]
            final_score = np.log(
                np.clip(probability, 1e-7, 1 - 1e-7)
                / np.clip(1 - probability, 1e-7, 1),
            )
            final_head_details = {"classifier": "random_forest", "rf_trees": args.rf_trees}
        else:
            final_score, best_epoch, best_ap = fit_neural_head(
                final_train_embeddings,
                y[final_sampled_train],
                final_test_embeddings,
                args,
                args.folds + 1,
            )
            final_head_details = {
                "classifier": args.head,
                "head_best_epoch": best_epoch,
                "mlp_inner_validation_average_precision": best_ap,
            }
        final_result = confusion_metrics(y[final_test], final_score)
        final_result.update({
            "stage": "final_test",
            "history_hours": args.history_hours,
            "embedding_features": int(final_embeddings.shape[1]),
            "development_rows": len(development),
            "train_rows_after_undersampling": len(final_sampled_train),
            "train_sep": int(y[final_sampled_train].sum()),
            "train_nsep": int((y[final_sampled_train] == 0).sum()),
            "n_cases": len(final_test),
            "test_sep": int(y[final_test].sum()),
            **final_head_details,
        })
        pd.DataFrame([final_result]).to_csv(output / "final_test_metrics.csv", index=False)
        final_frame = windows.loc[final_test, ["window_begin", "window_end", args.label_column]].copy()
        final_frame = final_frame.rename(columns={args.label_column: "target_label"})
        final_frame["source_window_row"] = final_test
        final_frame["model"] = f"mantis8m_pretrained_{args.head}"
        final_frame["score"] = final_score
        final_frame["prediction_sep"] = (final_score >= 0.0).astype(np.int8)
        final_frame.to_csv(output / "final_test_predictions.csv", index=False)
        print("\nFinal independent-test metrics:")
        print(pd.DataFrame([final_result])[metrics].round(4).to_string(index=False))
    configuration = vars(args).copy()
    configuration.update({
        "final_test_accessed": bool(args.run_final_test),
        "model": f"frozen_mantis8m_{args.encoder_init}_plus_{args.head}",
    })
    (output / "configuration.json").write_text(json.dumps(configuration, default=str, indent=2), encoding="utf-8")
    protocol = {
        "input": f"previous {args.history_hours} hours of log10 proton flux and log10 XRS-B",
        "encoder": (
            f"frozen pretrained {args.checkpoint}; each of two channels resized to 512 then encoded separately"
            if args.encoder_init == "pretrained" else
            f"frozen randomly initialized Mantis-8M encoder (seed {args.encoder_seed}); "
            "each of two channels resized to 512 then encoded separately"
        ),
        "classifier": {
            "ridge": "StandardScaler + RidgeClassifierCV on concatenated Mantis embeddings",
            "random_forest": f"RandomForestClassifier ({args.rf_trees} trees) on concatenated Mantis embeddings",
            "mlp": "StandardScaler + BatchNorm/Linear/GELU/Dropout MLP on concatenated Mantis embeddings; stratified inner sampled-training split used only for AP early stopping",
            "layernorm_linear": "LayerNorm + linear logit head on frozen concatenated Mantis embeddings; stratified inner sampled-training split used only for AP early stopping",
        }[args.head],
        "imbalance": f"training-only SEP:NSEP = 1:{args.negative_per_positive} undersampling",
        "split": "locked manifest; five-fold CV only on development rows",
        "final_test_rule": (
            "final-test rows were excluded from imputation, sampling, scaling, and classifier fitting; "
            "they were encoded and scored only after the final development-only head refit"
            if args.run_final_test else
            "final-test rows were excluded from imputation, interpolation, Mantis encoding, sampling, scaling, head fitting, and scoring"
        ),
        "final_test_scored": bool(args.run_final_test),
    }
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    print("\nDevelopment-CV mean +/- standard deviation:")
    print(summary.round(4).to_string())
    if not args.run_final_test:
        print("\nFinal test was not accessed.")


if __name__ == "__main__":
    main()
