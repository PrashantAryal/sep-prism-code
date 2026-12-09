#!/usr/bin/env python3
"""Create one reproducible random-stratified final holdout manifest.

The resulting CSV assigns every daily window to either ``development`` or
``final_test``.  It must be created once, committed to the experiment output,
and reused unchanged by every final-model run.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from run_experiments import read_windows


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--label-column", default="Future_OSEP_label")
    parser.add_argument("--test-fraction", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main(args: argparse.Namespace | None = None) -> None:
    """Create a split from the CLI or directly from a notebook."""
    if args is None:
        args = arguments()
    if not 0 < args.test_fraction < 0.5:
        raise ValueError("--test-fraction must be between 0 and 0.5.")
    args.data_root = args.data_root.expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = args.output_dir / "split_manifest.csv"
    metadata_path = args.output_dir / "split_metadata.json"
    if manifest_path.exists() or metadata_path.exists():
        raise FileExistsError(
            f"{args.output_dir} already contains a split manifest. Reuse it; do not overwrite it."
        )

    windows = read_windows(args.data_root)
    if args.label_column not in windows.columns:
        raise ValueError(f"Missing label column: {args.label_column}")
    y = pd.to_numeric(windows[args.label_column], errors="raise").to_numpy(dtype=np.int8)
    if not np.isin(y, [0, 1]).all():
        raise ValueError(f"{args.label_column} must contain only binary 0/1 values.")

    all_index = np.arange(len(windows))
    development, final_test = train_test_split(
        all_index, test_size=args.test_fraction, stratify=y, random_state=args.seed
    )
    role = np.full(len(windows), "development", dtype=object)
    role[final_test] = "final_test"
    manifest = windows[["window_begin", "window_end", args.label_column]].copy()
    manifest.insert(0, "source_window_row", all_index)
    manifest["dataset_role"] = role
    manifest.to_csv(manifest_path, index=False)

    metadata = {
        "split_type": "random_stratified_final_holdout",
        "test_fraction_requested": args.test_fraction,
        "seed": args.seed,
        "label_column": args.label_column,
        "n_total": int(len(windows)),
        "n_development": int(len(development)),
        "n_final_test": int(len(final_test)),
        "development_sep": int(y[development].sum()),
        "final_test_sep": int(y[final_test].sum()),
        "instruction": "The final_test rows must not be used for model selection, fitting, resampling, imputation, scaling, shapelet mining, or threshold selection.",
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2))
    print(f"Wrote {manifest_path}")


if __name__ == "__main__":
    main()
