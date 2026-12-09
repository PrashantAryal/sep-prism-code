#!/usr/bin/env python3
"""Native 24-hour frozen NuTime + Ridge experiment for SEP-PRISM.

NuTime's published checkpoint accepts 288 five-minute observations per
channel. This runner therefore deliberately supports only the native 24-hour
SEP-PRISM history: two raw log10 channels (proton flux and XRS-B), no global
scaling, no resampling, frozen encoder, and a Ridge head. The locked
Final-test rows are only encoded and scored after an explicit development-only
refit requested with ``--run-final-test``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeClassifierCV
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from run_experiments import SAMPLES_PER_DAY, make_raw_features, read_windows, undersample_training
from run_mantis_ridge_development_cv import confusion_metrics, positive_int, read_split_rows


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--split-dir", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--run-name", default="nutime_ridge_24h_development_cv")
    parser.add_argument("--nutime-root", type=Path, required=True,
                        help="NuTime repository containing configs/ and ckpt/checkpoint_bias9.pth.")
    parser.add_argument("--nutime-adapter-root", type=Path,
                        default=Path("external_adapters/nutime"),
                        help="Directory containing the bundled sep_prism_nutime_adapter.py.")
    parser.add_argument("--label-column", default="Future_OSEP_label")
    parser.add_argument("--history-hours", type=int, choices=(24,), default=24,
                        help="NuTime checkpoint is evaluated only at its native 288-step (24-hour) length.")
    parser.add_argument("--encoder-init", choices=("pretrained", "random"), default="pretrained")
    parser.add_argument("--encoder-seed", type=int, default=None)
    parser.add_argument("--folds", type=positive_int, default=5)
    parser.add_argument("--negative-per-positive", type=positive_int, default=5)
    parser.add_argument("--batch-size", type=positive_int, default=128)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-final-test", action="store_true",
                        help="After development CV, refit on development data only and score the locked final test once.")
    return parser.parse_args()


def _call(factory, config):
    dummy = SimpleNamespace(samples=None, targets=None)
    for values in ((config, dummy), (config,)):
        try:
            return factory(*values)
        except TypeError:
            continue
    raise RuntimeError(f"Could not construct NuTime object from {factory.__name__}.")


def _tensor(output: torch.Tensor | tuple[torch.Tensor, ...]) -> torch.Tensor:
    return output if torch.is_tensor(output) else output[0]


class NuTimeEncoder(nn.Module):
    """Frozen NuTimeBB encoder; encodes each SEP-PRISM channel separately."""

    def __init__(
        self,
        init: str,
        root: Path,
        adapter_root: Path,
        channels: int = 2,
        steps: int = SAMPLES_PER_DAY,
    ):
        super().__init__()
        if steps != SAMPLES_PER_DAY:
            raise ValueError("NuTime is restricted to the native 288-step input in this runner.")
        if not (adapter_root / "sep_prism_nutime_adapter.py").is_file():
            raise FileNotFoundError(
                "Bundled NuTime adapter not found: expected "
                f"{adapter_root / 'sep_prism_nutime_adapter.py'}"
            )
        adapter_text = str(adapter_root)
        if adapter_text in sys.path:
            sys.path.remove(adapter_text)
        root_text = str(root)
        if root_text in sys.path:
            sys.path.remove(root_text)
        # Keep NuTime's own source tree ahead of SEP-PRISM's identically
        # named ``src`` directory while the adapter imports its dependencies.
        sys.path.insert(0, root_text)
        sys.path.insert(0, adapter_text)
        for module_name in tuple(sys.modules):
            if module_name == "src" or module_name.startswith("src."):
                del sys.modules[module_name]
        nutime_src = root / "src"
        if not nutime_src.is_dir():
            raise FileNotFoundError(f"NuTime source directory not found: {nutime_src}")
        # NuTime's ``src`` has no package marker, while SEP-PRISM's competing
        # ``src`` package may be discovered later on sys.path. Register a
        # minimal package whose search path is exclusively NuTime's source
        # directory so the bundled adapter imports the intended config/models.
        nutime_package = types.ModuleType("src")
        nutime_package.__path__ = [str(nutime_src)]
        nutime_package.__package__ = "src"
        sys.modules["src"] = nutime_package

        # The bundled adapter is a minimal strict checkpoint loader. It
        # replaces NuTime's classifier with Identity so its output is the
        # 128-dimensional CLS representation.
        from sep_prism_nutime_adapter import NuTimeBackbone

        backbone = NuTimeBackbone(init, root, sequence_length=steps)
        self.model = backbone.model
        probe = torch.randn(2, 1, steps)
        self.model.eval()
        with torch.no_grad():
            output = _tensor(self.model(probe))
        if output.ndim != 2 or output.shape[1] != 128:
            raise RuntimeError(f"Expected NuTime's 128-dimensional CLS output, received {tuple(output.shape)}.")
        self.channels = channels
        self.steps = steps
        self.features_per_channel = int(output.shape[1])
        self.out_dim = channels * self.features_per_channel

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[1:] != (self.channels, self.steps):
            raise ValueError(f"Expected (batch, {self.channels}, {self.steps}), received {tuple(x.shape)}.")
        batch = x.shape[0]
        embeddings = _tensor(self.model(x.reshape(batch * self.channels, 1, self.steps)))
        return embeddings.reshape(batch, -1)


def as_channels(flat: np.ndarray) -> np.ndarray:
    if flat.shape[1] != 2 * SAMPLES_PER_DAY:
        raise ValueError(f"Expected 576 flattened values, received {flat.shape[1]}.")
    return np.stack([flat[:, :SAMPLES_PER_DAY], flat[:, SAMPLES_PER_DAY:]], axis=1).astype(np.float32, copy=False)


@torch.no_grad()
def encode(encoder: NuTimeEncoder, channels: np.ndarray, device: torch.device, batch_size: int) -> np.ndarray:
    encoder.eval()
    frames: list[np.ndarray] = []
    for start in range(0, len(channels), batch_size):
        x = torch.as_tensor(channels[start:start + batch_size], dtype=torch.float32, device=device)
        frames.append(encoder(x).cpu().numpy().astype(np.float32, copy=False))
    return np.concatenate(frames, axis=0)


def main(args: argparse.Namespace | None = None) -> None:
    if args is None:
        args = arguments()
    for name in ("data_root", "split_dir", "results_dir", "nutime_root", "nutime_adapter_root"):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    if args.encoder_seed is None:
        args.encoder_seed = args.seed
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("--device cuda was requested but CUDA is unavailable. Use --device cpu instead.")
    if not (args.nutime_root / "ckpt" / "checkpoint_bias9.pth").is_file():
        raise FileNotFoundError("NuTime checkpoint not found under --nutime-root/ckpt/checkpoint_bias9.pth.")

    output = args.results_dir / args.run_name
    output.mkdir(parents=True, exist_ok=True)
    windows = read_windows(args.data_root)
    y = pd.to_numeric(windows[args.label_column], errors="raise").to_numpy(dtype=np.int8)
    if not np.isin(y, [0, 1]).all():
        raise ValueError(f"{args.label_column} must be binary 0/1.")
    development, final_test = read_split_rows(args.split_dir / "split_manifest.csv", windows, args.label_column)
    raw_x, _ = make_raw_features(args.data_root, windows)  # two 288-step log10 channels

    torch.manual_seed(args.encoder_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.encoder_seed)
    device = torch.device(args.device)
    encoder = NuTimeEncoder(
        args.encoder_init, args.nutime_root, args.nutime_adapter_root,
    ).to(device).eval()
    for parameter in encoder.parameters():
        parameter.requires_grad = False

    splitter = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    metrics = ["tss", "hss", "average_precision", "roc_auc", "precision", "recall", "f1", "far"]
    rows: list[dict] = []
    predictions: list[pd.DataFrame] = []
    for fold, (relative_train, relative_validation) in enumerate(splitter.split(development, y[development]), start=1):
        real_train = development[relative_train]
        validation = development[relative_validation]
        sampled_train = undersample_training(real_train, y, args.negative_per_positive, args.seed + fold)
        imputer = SimpleImputer(strategy="median", keep_empty_features=True)
        imputer.fit(raw_x[real_train])
        fold_rows = np.concatenate([sampled_train, validation])
        embeddings = encode(
            encoder,
            as_channels(imputer.transform(raw_x[fold_rows]).astype(np.float32)),
            device,
            args.batch_size,
        )
        train_embeddings = embeddings[:len(sampled_train)]
        validation_embeddings = embeddings[len(sampled_train):]
        scaler = StandardScaler()
        train_embeddings = scaler.fit_transform(train_embeddings)
        validation_embeddings = scaler.transform(validation_embeddings)
        classifier = RidgeClassifierCV(alphas=np.logspace(-3, 3, 10))
        classifier.fit(train_embeddings, y[sampled_train])
        score = classifier.decision_function(validation_embeddings)
        result = confusion_metrics(y[validation], score)
        result.update({
            "fold": fold,
            "stage": "development_cv",
            "model": f"nutime_{args.encoder_init}_ridge",
            "history_hours": 24,
            "embedding_features": int(embeddings.shape[1]),
            "real_train_rows": len(real_train),
            "train_rows_after_undersampling": len(sampled_train),
            "train_sep": int(y[sampled_train].sum()),
            "train_nsep": int((y[sampled_train] == 0).sum()),
            "validation_rows": len(validation),
            "validation_sep": int(y[validation].sum()),
        })
        rows.append(result)
        frame = windows.loc[validation, ["window_begin", "window_end", args.label_column]].copy()
        frame = frame.rename(columns={args.label_column: "target_label"})
        frame["source_window_row"] = validation
        frame["fold"] = fold
        frame["model"] = result["model"]
        frame["score"] = score
        frame["prediction_sep"] = (score >= 0.0).astype(np.int8)
        predictions.append(frame)
        print(f"development CV fold {fold}/{args.folds}: " + json.dumps(result, default=float))

    fold_metrics = pd.DataFrame(rows)
    summary = fold_metrics[metrics].agg(["mean", "std"]).T
    fold_metrics.to_csv(output / "development_cv_fold_metrics.csv", index=False)
    summary.to_csv(output / "development_cv_summary.csv")
    pd.concat(predictions, ignore_index=True).to_csv(output / "development_oof_predictions.csv", index=False)

    final_result: dict[str, float | int | str] | None = None
    if args.run_final_test:
        # Fit every learned preprocessing step and the Ridge head on development
        # rows only. Test rows are first used below, solely for final scoring.
        final_sampled_train = undersample_training(
            development, y, args.negative_per_positive, args.seed + 10_000,
        )
        final_imputer = SimpleImputer(strategy="median", keep_empty_features=True)
        final_imputer.fit(raw_x[development])
        final_rows = np.concatenate([final_sampled_train, final_test])
        final_embeddings = encode(
            encoder,
            as_channels(final_imputer.transform(raw_x[final_rows]).astype(np.float32)),
            device,
            args.batch_size,
        )
        final_train_embeddings = final_embeddings[:len(final_sampled_train)]
        final_test_embeddings = final_embeddings[len(final_sampled_train):]
        final_scaler = StandardScaler()
        final_train_embeddings = final_scaler.fit_transform(final_train_embeddings)
        final_test_embeddings = final_scaler.transform(final_test_embeddings)
        final_classifier = RidgeClassifierCV(alphas=np.logspace(-3, 3, 10))
        final_classifier.fit(final_train_embeddings, y[final_sampled_train])
        final_score = final_classifier.decision_function(final_test_embeddings)
        final_result = confusion_metrics(y[final_test], final_score)
        final_result.update({
            "stage": "final_test",
            "model": f"nutime_{args.encoder_init}_ridge",
            "history_hours": 24,
            "embedding_features": int(final_embeddings.shape[1]),
            "development_rows": len(development),
            "train_rows_after_undersampling": len(final_sampled_train),
            "train_sep": int(y[final_sampled_train].sum()),
            "train_nsep": int((y[final_sampled_train] == 0).sum()),
            "n_cases": len(final_test),
            "test_sep": int(y[final_test].sum()),
        })
        pd.DataFrame([final_result]).to_csv(output / "final_test_metrics.csv", index=False)
        final_frame = windows.loc[final_test, ["window_begin", "window_end", args.label_column]].copy()
        final_frame = final_frame.rename(columns={args.label_column: "target_label"})
        final_frame["source_window_row"] = final_test
        final_frame["model"] = final_result["model"]
        final_frame["score"] = final_score
        final_frame["prediction_sep"] = (final_score >= 0.0).astype(np.int8)
        final_frame.to_csv(output / "final_test_predictions.csv", index=False)
        print("\nFinal independent-test metrics:")
        print(pd.DataFrame([final_result])[metrics].round(4).to_string(index=False))

    configuration = vars(args).copy()
    configuration.update({
        "model": f"frozen_nutime_{args.encoder_init}_plus_ridge",
        "final_test_accessed": bool(args.run_final_test),
    })
    (output / "configuration.json").write_text(json.dumps(configuration, default=str, indent=2), encoding="utf-8")
    protocol = {
        "input": "previous 24 hours of raw log10 proton flux and raw log10 XRS-B",
        "normalization": "NuTime's native per-16-step shape normalization with each block mean/SD embedded by the encoder; no global scaling and no resampling",
        "encoder": (
            "frozen NuTime BYOL checkpoint_bias9.pth; two channels encoded separately then concatenated"
            if args.encoder_init == "pretrained" else
            f"frozen randomly initialized NuTime architecture (seed {args.encoder_seed}); two channels encoded separately then concatenated"
        ),
        "classifier": "StandardScaler + RidgeClassifierCV on concatenated NuTime CLS embeddings",
        "imbalance": f"training-only SEP:NSEP = 1:{args.negative_per_positive} undersampling",
        "split": "locked manifest; five-fold CV only on development rows",
        "final_test_rule": (
            "final-test rows were excluded from imputation, NuTime encoding, undersampling, scaling, and fitting; "
            "they were encoded and scored only after final development-only refit"
            if args.run_final_test else
            "final-test rows were excluded from imputation, NuTime encoding, undersampling, scaling, fitting, and scoring"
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
