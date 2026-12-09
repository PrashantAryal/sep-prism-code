#!/usr/bin/env python3
"""Development-only frozen MOMENT-global + Ridge experiment for SEP-PRISM.

The previous 6 or 24 hours of log10 proton flux and log10 XRS-B are globally
scaled using only real outer-training rows. MOMENT RevIN is replaced with an
identity normalizer, each channel is zero-left-padded to 512 observations with
an input mask, and frozen per-channel embeddings feed a Ridge or RBF-SVM probe.
The locked final-test rows are never used or scored.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeClassifierCV
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from run_experiments import SAMPLES_PER_DAY, make_raw_features, read_windows, undersample_training
from run_mantis_ridge_development_cv import confusion_metrics, positive_int, read_split_rows, select_history


SEQUENCE_LENGTH = 512
CHANNELS = 2
EMBEDDING_PER_CHANNEL = 512
SVM_C_GRID = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0, 10000.0)


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--split-dir", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--run-name", default="moment_global_ridge_24h_development_cv")
    parser.add_argument("--label-column", default="Future_OSEP_label")
    parser.add_argument("--history-hours", choices=(6, 24), type=int, default=24)
    parser.add_argument("--checkpoint", default="AutonLab/MOMENT-1-small")
    parser.add_argument("--encoder-init", choices=("pretrained", "random"), default="pretrained",
                        help="Use the pretrained encoder or a matched frozen random-weight control.")
    parser.add_argument("--encoder-seed", type=int, default=42,
                        help="Random-weight encoder seed; irrelevant for --encoder-init pretrained.")
    parser.add_argument("--classifier", choices=("ridge", "svm_rbf", "layernorm_linear"), default="ridge")
    parser.add_argument("--svm-inner-folds", type=positive_int, default=3,
                        help="Inner stratified folds for C selection when --classifier svm_rbf.")
    parser.add_argument("--n-jobs", type=int, default=-1,
                        help="CPU workers used only by the RBF-SVM inner grid search.")
    parser.add_argument("--linear-learning-rate", type=float, default=1e-3)
    parser.add_argument("--linear-weight-decay", type=float, default=1e-2)
    parser.add_argument("--linear-batch-size", type=positive_int, default=64)
    parser.add_argument("--linear-max-epochs", type=positive_int, default=80)
    parser.add_argument("--linear-patience", type=positive_int, default=10)
    parser.add_argument("--run-final-test", action="store_true",
                        help="After development CV, refit on all development rows and score the locked final test once.")
    parser.add_argument("--folds", type=positive_int, default=5)
    parser.add_argument("--negative-per-positive", type=positive_int, default=5)
    parser.add_argument("--batch-size", type=positive_int, default=128)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


class Identity(nn.Module):
    """Disable MOMENT's per-window RevIN normalizer for the global-level variant."""

    def forward(self, x: torch.Tensor, mask=None, mode: str = "norm") -> torch.Tensor:
        return x


def as_channels(flat: np.ndarray, steps: int) -> np.ndarray:
    if flat.shape[1] != CHANNELS * steps:
        raise ValueError(f"Expected {CHANNELS * steps} values, received {flat.shape[1]}.")
    return np.stack([flat[:, :steps], flat[:, steps:]], axis=1).astype(np.float32, copy=False)


def reset_to_random_weights(model: nn.Module, seed: int) -> None:
    """Remove checkpoint information while retaining the exact MOMENT architecture."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    for module in model.modules():
        reset = getattr(module, "reset_parameters", None)
        if callable(reset):
            reset()
        # T5-style LayerNorm weights are parameters rather than resettable layers.
        if module.__class__.__name__.endswith("LayerNorm") and hasattr(module, "weight"):
            if module.weight is not None:
                nn.init.ones_(module.weight)
            if getattr(module, "bias", None) is not None:
                nn.init.zeros_(module.bias)


def load_moment(checkpoint: str, device: torch.device, encoder_init: str, encoder_seed: int):
    from momentfm import MOMENTPipeline

    model = MOMENTPipeline.from_pretrained(checkpoint, model_kwargs={"task_name": "embedding"})
    model.init()
    if encoder_init == "random":
        reset_to_random_weights(model, encoder_seed)
    model.normalizer = Identity()
    model = model.to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad = False
    return model


@torch.no_grad()
def encode(model, channels: np.ndarray, steps: int, device: torch.device, batch_size: int) -> np.ndarray:
    """Encode channels independently using the original MOMENT 288-to-512 mask protocol."""
    frames: list[np.ndarray] = []
    mask_template = torch.ones(batch_size * CHANNELS, SEQUENCE_LENGTH, device=device)
    mask_template[:, :SEQUENCE_LENGTH - steps] = 0
    for start in range(0, len(channels), batch_size):
        batch = channels[start:start + batch_size]
        n_rows = len(batch)
        flattened = batch.reshape(n_rows * CHANNELS, steps)
        padded = torch.zeros(n_rows * CHANNELS, 1, SEQUENCE_LENGTH, dtype=torch.float32, device=device)
        padded[:, 0, SEQUENCE_LENGTH - steps:] = torch.as_tensor(flattened, dtype=torch.float32, device=device)
        embeddings = model(
            x_enc=padded,
            input_mask=mask_template[:n_rows * CHANNELS],
        ).embeddings.float()
        if embeddings.ndim != 2 or embeddings.shape[1] != EMBEDDING_PER_CHANNEL:
            raise RuntimeError(f"Unexpected MOMENT embedding shape: {tuple(embeddings.shape)}")
        frames.append(embeddings.cpu().numpy().reshape(n_rows, -1).astype(np.float32, copy=False))
    return np.concatenate(frames, axis=0)


def fit_classifier(
    train_x: np.ndarray,
    train_y: np.ndarray,
    args: argparse.Namespace,
    fold: int,
):
    if args.classifier == "ridge":
        return RidgeClassifierCV(alphas=np.logspace(-3, 3, 10)).fit(train_x, train_y), None

    inner = StratifiedKFold(
        n_splits=args.svm_inner_folds,
        shuffle=True,
        random_state=args.seed + fold,
    )
    search = GridSearchCV(
        estimator=SVC(kernel="rbf", gamma="scale"),
        param_grid={"C": SVM_C_GRID},
        scoring="average_precision",
        cv=inner,
        n_jobs=args.n_jobs,
        refit=True,
    )
    search.fit(train_x, train_y)
    return search.best_estimator_, float(search.best_params_["C"])


class MomentLayerNormLinear(nn.Module):
    """Frozen MOMENT embedding head: LayerNorm followed by one SEP logit."""

    def __init__(self, input_features: int):
        super().__init__()
        self.layers = nn.Sequential(nn.LayerNorm(input_features), nn.Linear(input_features, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x).squeeze(1)


def fit_layernorm_linear(
    train_x: np.ndarray,
    train_y: np.ndarray,
    validation_x: np.ndarray,
    args: argparse.Namespace,
    fold: int,
) -> tuple[np.ndarray, int, float]:
    """Fit the frozen-embedding linear head with a training-only AP early-stop split."""
    torch.manual_seed(args.seed + fold)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed + fold)
    fit_indices, early_stop_indices = train_test_split(
        np.arange(len(train_y)), test_size=0.10, stratify=train_y, random_state=args.seed + fold,
    )
    device = torch.device(args.device)
    model = MomentLayerNormLinear(train_x.shape[1]).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.linear_learning_rate, weight_decay=args.linear_weight_decay,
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
    for epoch in range(1, args.linear_max_epochs + 1):
        model.train()
        ordering = torch.randperm(len(fit_x), device=device)
        for start in range(0, len(ordering), args.linear_batch_size):
            batch = ordering[start:start + args.linear_batch_size]
            optimizer.zero_grad(set_to_none=True)
            loss = loss_function(model(fit_x[batch]), fit_y[batch])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            early_score = model(early_x).cpu().numpy()
        ap = float(average_precision_score(early_y, early_score))
        if ap > best_ap + 1e-12:
            best_ap = ap
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= args.linear_patience:
                break
    if best_state is None:
        raise RuntimeError("LayerNorm-linear head failed to produce an early-stopping checkpoint.")
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        score = model(torch.as_tensor(validation_x, dtype=torch.float32, device=device)).cpu().numpy()
    return score, best_epoch, best_ap


def main(args: argparse.Namespace | None = None) -> None:
    if args is None:
        args = arguments()
    for name in ("data_root", "split_dir", "results_dir"):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("--device cuda was requested but CUDA is unavailable. Use --device cpu instead.")
    if args.run_final_test and args.encoder_init != "pretrained":
        raise ValueError("Final-test evaluation is allowed only for --encoder-init pretrained.")
    if args.run_final_test and args.classifier == "layernorm_linear":
        raise ValueError(
            "The experimental LayerNorm-linear MOMENT head is development-CV only; omit --run-final-test."
        )
    output = args.results_dir / args.run_name
    output.mkdir(parents=True, exist_ok=True)

    windows = read_windows(args.data_root)
    y = pd.to_numeric(windows[args.label_column], errors="raise").to_numpy(dtype=np.int8)
    if not np.isin(y, [0, 1]).all():
        raise ValueError(f"{args.label_column} must be binary 0/1.")
    development, final_test = read_split_rows(args.split_dir / "split_manifest.csv", windows, args.label_column)
    raw_full, _ = make_raw_features(args.data_root, windows)  # two 288-step log10 channels
    raw_x = select_history(raw_full, args.history_hours)
    steps = args.history_hours * 12

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device)
    model = load_moment(args.checkpoint, device, args.encoder_init, args.encoder_seed)
    splitter = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    metrics = ["tss", "hss", "average_precision", "roc_auc", "precision", "recall", "f1", "far"]
    rows: list[dict] = []
    predictions: list[pd.DataFrame] = []
    for fold, (relative_train, relative_validation) in enumerate(splitter.split(development, y[development]), start=1):
        real_train = development[relative_train]
        validation = development[relative_validation]
        sampled_train = undersample_training(real_train, y, args.negative_per_positive, args.seed + fold)

        # Fit all preprocessing only on real outer-training windows.
        imputer = SimpleImputer(strategy="median", keep_empty_features=True)
        imputer.fit(raw_x[real_train])
        real_train_channels = as_channels(imputer.transform(raw_x[real_train]).astype(np.float32), steps)
        global_mean = real_train_channels.mean(axis=(0, 2), keepdims=True)
        global_std = real_train_channels.std(axis=(0, 2), keepdims=True)
        global_std = np.maximum(global_std, 1e-6)
        fold_rows = np.concatenate([sampled_train, validation])
        fold_channels = as_channels(imputer.transform(raw_x[fold_rows]).astype(np.float32), steps)
        embeddings = encode(model, (fold_channels - global_mean) / global_std, steps, device, args.batch_size)
        train_embeddings = embeddings[:len(sampled_train)]
        validation_embeddings = embeddings[len(sampled_train):]
        if args.classifier == "layernorm_linear":
            score, best_epoch, best_ap = fit_layernorm_linear(
                train_embeddings, y[sampled_train], validation_embeddings, args, fold,
            )
            selected_c = None
            head_details: dict[str, float | int | None] = {
                "head_best_epoch": best_epoch,
                "linear_inner_validation_average_precision": best_ap,
            }
        else:
            scaler = StandardScaler()
            train_embeddings = scaler.fit_transform(train_embeddings)
            validation_embeddings = scaler.transform(validation_embeddings)
            classifier, selected_c = fit_classifier(train_embeddings, y[sampled_train], args, fold)
            score = classifier.decision_function(validation_embeddings)
            head_details = {}
        result = confusion_metrics(y[validation], score)
        result.update({
            "fold": fold,
            "stage": "development_cv",
            "model": f"moment_global_{args.classifier}_{args.encoder_init}",
            "history_hours": args.history_hours,
            "embedding_features": int(embeddings.shape[1]),
            "real_train_rows": len(real_train),
            "train_rows_after_undersampling": len(sampled_train),
            "train_sep": int(y[sampled_train].sum()),
            "train_nsep": int((y[sampled_train] == 0).sum()),
            "validation_rows": len(validation),
            "validation_sep": int(y[validation].sum()),
            "svm_selected_c": selected_c,
        })
        result.update(head_details)
        rows.append(result)
        frame = windows.loc[validation, ["window_begin", "window_end", args.label_column]].copy()
        frame = frame.rename(columns={args.label_column: "target_label"})
        frame["source_window_row"] = validation
        frame["fold"] = fold
        frame["model"] = f"moment_global_{args.classifier}_{args.encoder_init}"
        frame["score"] = score
        frame["prediction_sep"] = (score >= 0.0).astype(np.int8)
        predictions.append(frame)
        print(f"development CV fold {fold}/{args.folds}: " + json.dumps(result, default=float))

    fold_metrics = pd.DataFrame(rows)
    summary = fold_metrics[metrics].agg(["mean", "std"]).T
    fold_metrics.to_csv(output / "development_cv_fold_metrics.csv", index=False)
    summary.to_csv(output / "development_cv_summary.csv")
    pd.concat(predictions, ignore_index=True).to_csv(output / "development_oof_predictions.csv", index=False)

    if args.run_final_test:
        sampled_development = undersample_training(
            development, y, args.negative_per_positive, args.seed,
        )
        final_imputer = SimpleImputer(strategy="median", keep_empty_features=True)
        final_imputer.fit(raw_x[development])
        development_channels = as_channels(
            final_imputer.transform(raw_x[development]).astype(np.float32), steps,
        )
        final_mean = development_channels.mean(axis=(0, 2), keepdims=True)
        final_std = np.maximum(development_channels.std(axis=(0, 2), keepdims=True), 1e-6)
        final_rows = np.concatenate([sampled_development, final_test])
        final_channels = as_channels(
            final_imputer.transform(raw_x[final_rows]).astype(np.float32), steps,
        )
        final_embeddings = encode(
            model, (final_channels - final_mean) / final_std, steps, device, args.batch_size,
        )
        train_embeddings = final_embeddings[:len(sampled_development)]
        test_embeddings = final_embeddings[len(sampled_development):]
        final_scaler = StandardScaler()
        train_embeddings = final_scaler.fit_transform(train_embeddings)
        test_embeddings = final_scaler.transform(test_embeddings)
        final_classifier, final_selected_c = fit_classifier(
            train_embeddings, y[sampled_development], args, fold=0,
        )
        final_score = final_classifier.decision_function(test_embeddings)
        final_metrics = confusion_metrics(y[final_test], final_score)
        final_metrics.update({
            "stage": "final_test",
            "model": f"moment_global_{args.classifier}_{args.encoder_init}",
            "history_hours": args.history_hours,
            "embedding_features": int(final_embeddings.shape[1]),
            "development_rows": len(development),
            "development_sep": int(y[development].sum()),
            "train_rows_after_undersampling": len(sampled_development),
            "train_sep": int(y[sampled_development].sum()),
            "train_nsep": int((y[sampled_development] == 0).sum()),
            "n_cases": len(final_test),
            "test_sep": int(y[final_test].sum()),
            "svm_selected_c": final_selected_c,
        })
        pd.DataFrame([final_metrics]).to_csv(output / "final_test_metrics.csv", index=False)
        final_frame = windows.loc[final_test, ["window_begin", "window_end", args.label_column]].copy()
        final_frame = final_frame.rename(columns={args.label_column: "target_label"})
        final_frame["source_window_row"] = final_test
        final_frame["model"] = f"moment_global_{args.classifier}_{args.encoder_init}"
        final_frame["score"] = final_score
        final_frame["prediction_sep"] = (final_score >= 0.0).astype(np.int8)
        final_frame.to_csv(output / "final_test_predictions.csv", index=False)
        joblib.dump({
            "model_type": f"moment_global_{args.classifier}",
            "encoder_checkpoint": args.checkpoint,
            "encoder_initialization": args.encoder_init,
            "history_hours": args.history_hours,
            "input_steps": steps,
            "normalization": "log10 then development-fitted global per-channel scaling; MOMENT RevIN identity",
            "imputer": final_imputer,
            "global_mean": final_mean,
            "global_std": final_std,
            "embedding_scaler": final_scaler,
            "classifier": final_classifier,
            "threshold_decision_score": 0.0,
        }, output / "final_model_bundle.joblib")
        print("final test: " + json.dumps(final_metrics, default=float))
    configuration = vars(args).copy()
    configuration.update({
        "model": f"frozen_moment_global_plus_{args.classifier}",
        "encoder_initialization": args.encoder_init,
        "final_test_accessed": bool(args.run_final_test),
    })
    (output / "configuration.json").write_text(json.dumps(configuration, default=str, indent=2), encoding="utf-8")
    protocol = {
        "input": f"previous {args.history_hours} hours of log10 proton flux and log10 XRS-B",
        "normalization": "one global mean/SD per channel fitted on real outer-training rows only; MOMENT RevIN replaced by Identity",
        "encoder": (
            f"frozen {args.encoder_init} AutonLab/MOMENT-1-small encoder; channels encoded independently; "
            f"zero-left-padded {steps}-to-512 input with mask"
        ),
        "embedding": "MOMENT embedding output for each channel, concatenated to 1024 features per window",
        "classifier": (
            "StandardScaler + RidgeClassifierCV"
            if args.classifier == "ridge"
            else (
                "StandardScaler + RBF SVC; C selected from the MOMENT-paper grid by inner-CV average precision"
                if args.classifier == "svm_rbf"
                else "LayerNorm + linear logit head on frozen, concatenated MOMENT-global embeddings; "
                "stratified sampled-training split used only for AP early stopping"
            )
        ),
        "imbalance": f"training-only SEP:NSEP = 1:{args.negative_per_positive} undersampling",
        "split": "locked manifest; five-fold CV only on development rows",
        "final_test_rule": (
            "final-test rows were excluded from development-CV preprocessing, encoding, undersampling, fitting, and scoring; "
            "when --run-final-test is used, they are transformed once by development-fitted components and scored after final fit."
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
