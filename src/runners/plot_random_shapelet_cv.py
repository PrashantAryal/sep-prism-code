#!/usr/bin/env python3
"""Visualise train-mined random shapelets and their matches in unseen test days.

The input run must have been produced by run_random_shapelet_cv.py. Motifs are
never mined from the displayed test cases: the script only matches a fold's
frozen training motifs against examples in that fold's held-out test partition.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from run_experiments import SAMPLES_PER_DAY, make_raw_features, read_windows
from run_random_shapelet_cv import sliding_features


CHANNEL_INDEX = {"log_proton_flux": 0, "log_xrsb": 1}
CHANNEL_LABEL = {"log_proton_flux": "log proton flux", "log_xrsb": "log XRS-B"}


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--cv-dir", type=Path, required=True)
    parser.add_argument("--fold", type=int, default=1)
    parser.add_argument("--top", type=int, default=3, help="Influential motif matches to mark per case.")
    parser.add_argument(
        "--max-missing-fraction",
        type=float,
        default=0.02,
        help="Maximum missing fraction allowed in either plotted channel (default: 0.02).",
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args()


def select_motifs(table: pd.DataFrame, count: int, association: str) -> pd.DataFrame:
    return table[table["distance_association"] == association].nlargest(
        count, "absolute_distance_coefficient"
    )


def plot_motifs_individually(table: pd.DataFrame, top: int, destination: Path) -> None:
    """Save one image per training-mined motif; do not combine motifs in a grid."""
    destination.mkdir(parents=True, exist_ok=True)
    sep = select_motifs(table, top, "SEP_supporting_when_close")
    nsep = select_motifs(table, top, "NSEP_supporting_when_close")
    selected = pd.concat([sep, nsep], ignore_index=True)
    index = []
    for _, record in selected.iterrows():
        values = np.asarray(json.loads(record.shapelet_values), dtype=float)
        is_sep = record.distance_association == "SEP_supporting_when_close"
        colour = "tab:red" if is_sep else "tab:blue"
        direction = "SEP-supporting" if is_sep else "NSEP-supporting"
        figure, axis = plt.subplots(figsize=(7, 3.8))
        axis.plot(np.arange(len(values)) * 5, values, color=colour, linewidth=1.8)
        axis.axhline(0, color="0.7", linewidth=0.8)
        axis.set_title(
            f"#{record['rank']} {direction} | $\\beta_d$={record['distance_coefficient']:.3f}\n"
            f"{CHANNEL_LABEL[record['channel']]} | {record['length_minutes']} min | {record['normalisation']}",
            fontsize=9,
        )
        axis.set_xlabel("Minutes within motif")
        axis.set_ylabel("log flux" if record.normalisation == "raw_level" else "z-normalised value")
        figure.tight_layout()
        filename = (
            f"motif_{int(record['rank']):03d}_"
            f"{'SEP' if is_sep else 'NSEP'}_supporting.png"
        )
        figure.savefig(destination / filename, dpi=180, bbox_inches="tight")
        plt.close(figure)
        index.append(
            {
                "rank": int(record["rank"]),
                "association": direction,
                "file": filename,
                "channel": record["channel"],
                "length_minutes": int(record["length_minutes"]),
            }
        )
    pd.DataFrame(index).to_csv(destination / "motif_index.csv", index=False)


CASE_DEFINITIONS = {
    "TP": (1, 1),
    "TN": (0, 0),
    "FP": (0, 1),
    "FN": (1, 0),
}


def raw_missingness(raw_x: np.ndarray, source_row: int) -> tuple[int, int]:
    values = raw_x[source_row]
    return (
        int((~np.isfinite(values[:SAMPLES_PER_DAY])).sum()),
        int((~np.isfinite(values[SAMPLES_PER_DAY:])).sum()),
    )


def choose_case(
    predictions: pd.DataFrame,
    raw_x: np.ndarray,
    case_type: str,
    max_missing_fraction: float,
) -> tuple[pd.Series, int, int]:
    """Choose a confident example of one confusion-matrix outcome with usable raw data."""
    actual, predicted = CASE_DEFINITIONS[case_type]
    candidates = predictions[
        (predictions.target_label == actual) & (predictions.prediction_sep == predicted)
    ].copy()
    if candidates.empty:
        raise ValueError(f"Fold contains no {case_type} cases.")
    missing = [raw_missingness(raw_x, int(row)) for row in candidates.source_window_row]
    candidates["pf_missing"] = [item[0] for item in missing]
    candidates["xrs_missing"] = [item[1] for item in missing]
    maximum = int(np.floor(max_missing_fraction * SAMPLES_PER_DAY))
    candidates = candidates[
        (candidates.pf_missing <= maximum) & (candidates.xrs_missing <= maximum)
    ]
    if candidates.empty:
        raise ValueError(
            f"Fold contains no {case_type} case with <= {max_missing_fraction:.1%} missing "
            "samples in both channels. Increase --max-missing-fraction only if necessary."
        )
    # Explain the model decision: high SEP score for predicted SEP; low score
    # for predicted NSEP. This remains correct for FP and FN examples.
    row = candidates.loc[
        candidates.ridge_decision_score.idxmax()
        if predicted == 1
        else candidates.ridge_decision_score.idxmin()
    ]
    return row, int(row.pf_missing), int(row.xrs_missing)


def imputed_test_tensor(raw_x: np.ndarray, source_row: int, statistics: np.ndarray) -> np.ndarray:
    values = raw_x[source_row].astype(np.float32, copy=True)
    missing = ~np.isfinite(values)
    values[missing] = statistics[missing]
    return np.stack([values[:SAMPLES_PER_DAY], values[SAMPLES_PER_DAY:]])


def case_contributions(series: np.ndarray, motifs: pd.DataFrame) -> pd.DataFrame:
    """Recompute a held-out case's signed Ridge contribution for every motif."""
    records = []
    for _, motif in motifs.iterrows():
        channel = CHANNEL_INDEX[motif["channel"]]
        shapelet = np.asarray(json.loads(motif["shapelet_values"]), dtype=np.float32)
        features = sliding_features(
            series[channel : channel + 1], shapelet, motif["normalisation"] == "z_normalised"
        )[0]
        distance_contribution = motif["distance_coefficient"] * (
            (features[0] - motif["distance_scaler_mean"]) / motif["distance_scaler_scale"]
        )
        position_contribution = motif["position_coefficient"] * (
            (features[1] - motif["position_scaler_mean"]) / motif["position_scaler_scale"]
        )
        start = int(round(features[1] * (SAMPLES_PER_DAY - motif["length_steps"])))
        records.append(
            {
                "rank": int(motif["rank"]),
                "channel": motif["channel"],
                "length_steps": int(motif["length_steps"]),
                "total_contribution": float(distance_contribution + position_contribution),
                "best_match_start": start,
            }
        )
    return pd.DataFrame(records)


def plot_case(
    raw_x: np.ndarray,
    motifs: pd.DataFrame,
    imputer_statistics: np.ndarray,
    case: pd.Series,
    case_type: str,
    pf_missing: int,
    xrs_missing: int,
    top: int,
    destination: Path,
) -> pd.DataFrame:
    """Show one full held-out window and the motif matches driving its decision."""
    time_minutes = np.arange(-24 * 60, 0, 5)
    figure, axes = plt.subplots(2, 1, figsize=(13, 7), sharex=True)
    exported = []
    source_row = int(case.source_window_row)
    series = imputed_test_tensor(raw_x, source_row, imputer_statistics)
    raw_series = np.stack(
        [raw_x[source_row, :SAMPLES_PER_DAY], raw_x[source_row, SAMPLES_PER_DAY:]]
    )
    contributions = case_contributions(series, motifs)
    selected = (
        contributions.nlargest(top, "total_contribution")
        if int(case.prediction_sep) == 1
        else contributions.nsmallest(top, "total_contribution")
    )
    actual = "SEP" if int(case.target_label) else "NSEP"
    predicted = "SEP" if int(case.prediction_sep) else "NSEP"
    for _, item in selected.iterrows():
        exported.append(
            {
                "case_type": case_type,
                "source_window_row": source_row,
                "target_label": int(case.target_label),
                "prediction_sep": int(case.prediction_sep),
                "ridge_decision_score": float(case.ridge_decision_score),
                "pf_missing": pf_missing,
                "xrs_missing": xrs_missing,
                **item.to_dict(),
            }
        )
    for channel, channel_name in enumerate(("log_proton_flux", "log_xrsb")):
        axis = axes[channel]
        # Plot original raw values, not the imputed values used by the model.
        axis.plot(time_minutes, raw_series[channel], color="0.25", linewidth=1.1, label="observed input")
        channel_items = selected[selected.channel == channel_name].reset_index(drop=True)
        for number, (_, item) in enumerate(channel_items.iterrows()):
            start = int(item.best_match_start)
            end = min(start + int(item.length_steps) - 1, SAMPLES_PER_DAY - 1)
            colour = plt.cm.tab10(number)
            axis.plot(time_minutes[start : end + 1], raw_series[channel, start : end + 1], color=colour, linewidth=3.0)
            axis.axvspan(time_minutes[start], time_minutes[end], color=colour, alpha=0.13)
            axis.text(
                time_minutes[start],
                np.nanmax(raw_series[channel]),
                f"#{int(item['rank'])}: {item.total_contribution:+.2f}",
                color=colour,
                fontsize=8,
                va="bottom",
            )
        axis.set_ylabel(CHANNEL_LABEL[channel_name])
        if not channel_items.empty:
            axis.legend(loc="best", fontsize=8)
    figure.suptitle(
        f"{case_type} | Actual: {actual} | Predicted: {predicted} | "
        f"Ridge score: {case.ridge_decision_score:+.2f}\n"
        f"Held-out 24 h input window; missing PF/XRS: {pf_missing}/{xrs_missing} of {SAMPLES_PER_DAY}",
        fontsize=13,
    )
    axes[-1].set_xlabel("Minutes relative to forecast issue")
    figure.tight_layout()
    figure.savefig(destination, dpi=180, bbox_inches="tight")
    plt.close(figure)
    return pd.DataFrame(exported)


def main() -> None:
    args = arguments()
    if not 0 <= args.max_missing_fraction <= 1:
        raise ValueError("--max-missing-fraction must be between 0 and 1.")
    args.data_root = args.data_root.expanduser().resolve()
    args.cv_dir = args.cv_dir.expanduser().resolve()
    output = args.output_dir or args.cv_dir / f"interpretability_fold_{args.fold}"
    output = output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)

    motifs = pd.read_csv(args.cv_dir / f"shapelets_fold_{args.fold}.csv")
    required = {"shapelet_values", "distance_coefficient", "position_coefficient"}
    missing = required.difference(motifs.columns)
    if missing:
        raise ValueError(
            "This CV run predates interpretability exports. Re-run "
            "run_random_shapelet_cv.py first. Missing: " + ", ".join(sorted(missing))
        )
    predictions = pd.read_csv(args.cv_dir / "oof_predictions.csv")
    predictions = predictions[predictions.fold == args.fold].copy()
    preprocess = np.load(args.cv_dir / f"preprocessing_fold_{args.fold}.npz")
    windows = read_windows(args.data_root)
    raw_x, _ = make_raw_features(args.data_root, windows)

    plot_motifs_individually(motifs, args.top, output / "training_motifs")
    all_contributions = []
    selected_cases = []
    for case_type in ("TP", "TN", "FP", "FN"):
        case, pf_missing, xrs_missing = choose_case(
            predictions, raw_x, case_type, args.max_missing_fraction
        )
        actual = "SEP" if int(case.target_label) else "NSEP"
        predicted = "SEP" if int(case.prediction_sep) else "NSEP"
        filename = f"case_{case_type}_actual_{actual}_predicted_{predicted}.png"
        contributions = plot_case(
            raw_x,
            motifs,
            preprocess["imputer_statistics"],
            case,
            case_type,
            pf_missing,
            xrs_missing,
            args.top,
            output / filename,
        )
        all_contributions.append(contributions)
        selected_cases.append(
            {
                "case_type": case_type,
                "source_window_row": int(case.source_window_row),
                "window_begin": case.window_begin,
                "window_end": case.window_end,
                "actual": actual,
                "predicted": predicted,
                "ridge_decision_score": float(case.ridge_decision_score),
                "pf_missing": pf_missing,
                "xrs_missing": xrs_missing,
                "image": filename,
            }
        )
        print(f"Wrote {output / filename}")
    pd.DataFrame(selected_cases).to_csv(output / "selected_cases.csv", index=False)
    pd.concat(all_contributions, ignore_index=True).to_csv(
        output / "case_motif_contributions.csv", index=False
    )
    print(f"Wrote {output / 'training_motifs'}")
    print(f"Wrote {output / 'selected_cases.csv'}")
    print(f"Wrote {output / 'case_motif_contributions.csv'}")


if __name__ == "__main__":
    main()
