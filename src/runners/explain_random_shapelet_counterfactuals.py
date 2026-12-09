#!/usr/bin/env python3
"""Test-time counterfactual explanations for a random-shapelet Ridge run.

For one held-out TP, TN, FP, and FN case, this script makes two distinct
explanations.  First, it neutralises a motif's two scaled Ridge features
(distance and match position) to their training means.  This is an exact
feature-space ablation: it shows the smallest greedy set of motif evidence
whose removal changes the frozen Ridge decision.  Second, it linearly occludes
the raw matched interval and recomputes *all* shapelet matches.  The latter is
a useful robustness/sensitivity check, not a claim of physical causality.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plot_random_shapelet_cv import CHANNEL_INDEX, choose_case, imputed_test_tensor
from run_experiments import SAMPLES_PER_DAY, make_raw_features, read_windows
from run_random_shapelet_cv import sliding_features


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--cv-dir", type=Path, required=True)
    parser.add_argument("--fold", type=int, default=1)
    parser.add_argument("--top-raw-occlusions", type=int, default=5)
    parser.add_argument("--max-missing-fraction", type=float, default=0.02)
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args()


def motif_features_and_contributions(
    series: np.ndarray, motifs: pd.DataFrame, intercept: float
) -> tuple[pd.DataFrame, float]:
    """Reconstruct the exact frozen Ridge score for one imputed window."""
    rows = []
    for _, motif in motifs.iterrows():
        channel = CHANNEL_INDEX[motif["channel"]]
        shapelet = np.asarray(json.loads(motif["shapelet_values"]), dtype=np.float32)
        distance, position = sliding_features(
            series[channel : channel + 1], shapelet, motif["normalisation"] == "z_normalised"
        )[0]
        distance_z = (distance - motif["distance_scaler_mean"]) / motif["distance_scaler_scale"]
        position_z = (position - motif["position_scaler_mean"]) / motif["position_scaler_scale"]
        distance_contribution = motif["distance_coefficient"] * distance_z
        position_contribution = motif["position_coefficient"] * position_z
        start = int(round(position * (SAMPLES_PER_DAY - motif["length_steps"])))
        rows.append(
            {
                "rank": int(motif["rank"]),
                "channel": motif["channel"],
                "length_steps": int(motif["length_steps"]),
                "length_minutes": int(motif["length_minutes"]),
                "best_match_start": start,
                "best_match_minutes_before_issue": (SAMPLES_PER_DAY - start) * 5,
                "distance": float(distance),
                "position_fraction": float(position),
                "distance_contribution": float(distance_contribution),
                "position_contribution": float(position_contribution),
                "total_contribution": float(distance_contribution + position_contribution),
            }
        )
    table = pd.DataFrame(rows)
    return table, float(intercept + table["total_contribution"].sum())


def feature_ablation(contributions: pd.DataFrame, score: float) -> pd.DataFrame:
    """Greedily neutralise supporting motif features until the score changes sign."""
    predicted_sep = score >= 0
    candidates = contributions[
        contributions.total_contribution > 0 if predicted_sep else contributions.total_contribution < 0
    ].copy()
    candidates = candidates.sort_values("total_contribution", ascending=not predicted_sep)
    current = score
    rows = []
    for order, (_, motif) in enumerate(candidates.iterrows(), start=1):
        # Setting both scaled motif features to zero removes precisely this
        # motif's linear Ridge contribution; no test label is involved.
        current -= float(motif.total_contribution)
        rows.append(
            {
                "ablation_order": order,
                "rank": int(motif["rank"]),
                "channel": motif["channel"],
                "length_minutes": int(motif["length_minutes"]),
                "removed_total_contribution": float(motif["total_contribution"]),
                "score_after_ablation": current,
                "prediction_after_ablation": "SEP" if current >= 0 else "NSEP",
                "decision_flipped": bool((current >= 0) != predicted_sep),
            }
        )
        if (current >= 0) != predicted_sep:
            break
    return pd.DataFrame(rows)


def linearly_occlude(series: np.ndarray, channel: int, start: int, length: int) -> np.ndarray:
    """Replace one matched interval with an endpoint-interpolated log-flux path."""
    altered = series.copy()
    end = min(start + length, SAMPLES_PER_DAY)
    left = max(0, start - 1)
    right = min(SAMPLES_PER_DAY - 1, end)
    if left == right:
        altered[channel, start:end] = altered[channel, left]
    else:
        altered[channel, start:end] = np.interp(
            np.arange(start, end), [left, right], [altered[channel, left], altered[channel, right]]
        )
    return altered


def raw_occlusion_sensitivity(
    series: np.ndarray,
    contributions: pd.DataFrame,
    motifs: pd.DataFrame,
    intercept: float,
    original_score: float,
    count: int,
) -> pd.DataFrame:
    """Occlude the leading supporting raw intervals, recomputing every motif."""
    predicted_sep = original_score >= 0
    candidates = contributions[
        contributions.total_contribution > 0 if predicted_sep else contributions.total_contribution < 0
    ]
    candidates = candidates.sort_values("total_contribution", ascending=not predicted_sep).head(count)
    rows = []
    for _, motif in candidates.iterrows():
        altered = linearly_occlude(
            series,
            CHANNEL_INDEX[motif.channel],
            int(motif.best_match_start),
            int(motif.length_steps),
        )
        _, altered_score = motif_features_and_contributions(altered, motifs, intercept)
        rows.append(
            {
                "rank": int(motif["rank"]),
                "channel": motif["channel"],
                "length_minutes": int(motif["length_minutes"]),
                "occluded_start_minutes_before_issue": int(motif["best_match_minutes_before_issue"]),
                "original_score": original_score,
                "score_after_raw_occlusion": altered_score,
                "score_change": altered_score - original_score,
                "prediction_after_raw_occlusion": "SEP" if altered_score >= 0 else "NSEP",
                "decision_flipped": bool((altered_score >= 0) != predicted_sep),
            }
        )
    return pd.DataFrame(rows)


def plot_feature_ablation(table: pd.DataFrame, score: float, title: str, destination: Path) -> None:
    """One separate score-trajectory plot per held-out case."""
    values = np.r_[score, table.score_after_ablation.to_numpy(dtype=float)]
    figure, axis = plt.subplots(figsize=(7.5, 4.0))
    axis.plot(np.arange(len(values)), values, marker="o", color="tab:purple")
    axis.axhline(0, color="0.25", linewidth=1, linestyle="--", label="Ridge decision boundary")
    if len(table) <= 12:
        axis.set_xticks(np.arange(len(values)))
        axis.set_xticklabels(["original"] + [f"remove {rank}" for rank in table["rank"]], rotation=25)
        axis.set_xlabel("Greedy feature-level motif ablations")
    else:
        # Long explanations (for example, the FN case) need an uncluttered
        # trajectory. The CSV preserves the identity of every removed motif.
        ticks = sorted(set([0, len(table)] + list(range(10, len(table), 10))))
        axis.set_xticks(ticks)
        axis.set_xticklabels(["original" if step == 0 else str(step) for step in ticks])
        axis.set_xlabel("Number of leading supporting motifs neutralised")
    flip = table[table["decision_flipped"]]
    if not flip.empty:
        step = int(flip.iloc[0].ablation_order)
        axis.axvline(step, color="tab:red", linewidth=1, linestyle=":")
        axis.annotate(
            f"flip after {step} motifs",
            xy=(step, float(flip.iloc[0].score_after_ablation)),
            xytext=(5, 8),
            textcoords="offset points",
            color="tab:red",
            fontsize=9,
        )
    axis.set_ylabel("Ridge decision score")
    axis.set_title(title)
    axis.legend(loc="best")
    figure.tight_layout()
    figure.savefig(destination, dpi=180, bbox_inches="tight")
    plt.close(figure)


def main(args: argparse.Namespace | None = None) -> None:
    """Generate explanations from the CLI or directly from a notebook."""
    if args is None:
        args = arguments()
    if not 0 <= args.max_missing_fraction <= 1:
        raise ValueError("--max-missing-fraction must be between 0 and 1.")
    if args.top_raw_occlusions < 1:
        raise ValueError("--top-raw-occlusions must be at least 1.")
    args.data_root = args.data_root.expanduser().resolve()
    args.cv_dir = args.cv_dir.expanduser().resolve()
    output = (args.output_dir or args.cv_dir / f"counterfactuals_fold_{args.fold}").expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)

    motifs = pd.read_csv(args.cv_dir / f"shapelets_fold_{args.fold}.csv")
    predictions = pd.read_csv(args.cv_dir / "oof_predictions.csv")
    predictions = predictions[predictions.fold == args.fold].copy()
    preprocessing = np.load(args.cv_dir / f"preprocessing_fold_{args.fold}.npz")
    intercept = float(np.ravel(preprocessing["ridge_intercept"])[0])
    windows = read_windows(args.data_root)
    raw_x, _ = make_raw_features(args.data_root, windows)

    summaries = []
    for case_type in ("TP", "TN", "FP", "FN"):
        case, pf_missing, xrs_missing = choose_case(
            predictions, raw_x, case_type, args.max_missing_fraction
        )
        series = imputed_test_tensor(raw_x, int(case.source_window_row), preprocessing["imputer_statistics"])
        contributions, reconstructed_score = motif_features_and_contributions(series, motifs, intercept)
        ablations = feature_ablation(contributions, reconstructed_score)
        occlusions = raw_occlusion_sensitivity(
            series, contributions, motifs, intercept, reconstructed_score, args.top_raw_occlusions
        )
        contributions.to_csv(output / f"case_{case_type}_all_motif_contributions.csv", index=False)
        ablations.to_csv(output / f"case_{case_type}_feature_counterfactual.csv", index=False)
        occlusions.to_csv(output / f"case_{case_type}_raw_occlusion_sensitivity.csv", index=False)
        actual = "SEP" if int(case.target_label) else "NSEP"
        predicted = "SEP" if int(case.prediction_sep) else "NSEP"
        plot_feature_ablation(
            ablations,
            reconstructed_score,
            f"{case_type} | Actual: {actual} | Predicted: {predicted}",
            output / f"case_{case_type}_feature_ablation_score.png",
        )
        flip = ablations[ablations.decision_flipped]
        summaries.append(
            {
                "case_type": case_type,
                "source_window_row": int(case.source_window_row),
                "actual": actual,
                "predicted": predicted,
                "stored_ridge_score": float(case.ridge_decision_score),
                "reconstructed_ridge_score": reconstructed_score,
                "reconstruction_error": reconstructed_score - float(case.ridge_decision_score),
                "pf_missing": pf_missing,
                "xrs_missing": xrs_missing,
                "motifs_needed_for_feature_flip": int(flip.iloc[0].ablation_order) if not flip.empty else np.nan,
                "feature_flip_score": float(flip.iloc[0].score_after_ablation) if not flip.empty else np.nan,
                "any_single_raw_occlusion_flips": bool(occlusions.decision_flipped.any()),
            }
        )
        print(f"Wrote counterfactual outputs for {case_type}.")
    pd.DataFrame(summaries).to_csv(output / "counterfactual_case_summary.csv", index=False)
    print(f"Wrote {output / 'counterfactual_case_summary.csv'}")


if __name__ == "__main__":
    main()
