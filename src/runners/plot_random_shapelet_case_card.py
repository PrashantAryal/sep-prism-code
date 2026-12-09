#!/usr/bin/env python3
"""Create one presentation-ready, faithful random-shapelet Ridge case card.

The card shows a *held-out* 24-hour input window, the train-mined shapelets
that make the largest signed contribution to its frozen Ridge decision, and
their best-matching locations in the held-out window.  No motif is mined from
the displayed test case.

It also reconstructs the Ridge decision score as intercept + the sum of all
600 transformed-feature contributions.  A near-zero reconstruction error is
the appropriate faithfulness check for this additive model explanation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec

from plot_random_shapelet_cv import (
    CASE_DEFINITIONS,
    CHANNEL_INDEX,
    CHANNEL_LABEL,
    choose_case,
    imputed_test_tensor,
)
from run_experiments import SAMPLES_PER_DAY, make_raw_features, read_windows
from run_random_shapelet_cv import sliding_features, z_normalise


def positive_int(value: str) -> int:
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return result


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--cv-dir", type=Path, required=True)
    parser.add_argument("--fold", type=positive_int, default=1)
    parser.add_argument(
        "--case-type", choices=tuple(CASE_DEFINITIONS), default="TP",
        help="Held-out confusion-matrix outcome to present (default: TP).",
    )
    parser.add_argument(
        "--top", type=positive_int, default=3,
        help="Number of most influential shapelets shown on the card: 1–5 (default: 3).",
    )
    parser.add_argument(
        "--display-mode",
        choices=("full", "direct_patterns"),
        default="full",
        help=(
            "full: all strongest signed evidence; direct_patterns: only the strongest "
            "closer-than-typical patterns supporting the prediction (presentation view)."
        ),
    )
    parser.add_argument(
        "--max-missing-fraction", type=float, default=0.0,
        help="Require complete windows by default; relax only when necessary.",
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args()


def descriptor(values: np.ndarray) -> str:
    """A deliberately conservative, qualitative trend label for a shapelet."""
    values = np.asarray(values, dtype=float)
    if len(values) < 4 or not np.isfinite(values).all():
        return "irregular"
    scale = float(values.std())
    if scale < 1e-8:
        return "flat"
    section = max(1, len(values) // 4)
    change = float(values[-section:].mean() - values[:section].mean()) / scale
    slope = float(np.polyfit(np.arange(len(values)), values, 1)[0]) * len(values) / scale
    if change > 0.55 and slope > 0.20:
        return "overall rise"
    if change < -0.55 and slope < -0.20:
        return "overall decline"
    if float(values.max() - values.min()) / scale > 3.0:
        return "variable / burst-like"
    return "mixed / near-level"


def all_contributions(series: np.ndarray, motifs: pd.DataFrame) -> pd.DataFrame:
    """Exact signed contributions after the fitted scaler, one row per shapelet."""
    records: list[dict[str, object]] = []
    for _, motif in motifs.iterrows():
        channel = CHANNEL_INDEX[motif.channel]
        shapelet = np.asarray(json.loads(motif.shapelet_values), dtype=np.float32)
        distance, position = sliding_features(
            series[channel : channel + 1],
            shapelet,
            motif.normalisation == "z_normalised",
        )[0]
        distance_contribution = float(motif.distance_coefficient) * (
            (float(distance) - float(motif.distance_scaler_mean))
            / float(motif.distance_scaler_scale)
        )
        position_contribution = float(motif.position_coefficient) * (
            (float(position) - float(motif.position_scaler_mean))
            / float(motif.position_scaler_scale)
        )
        length = int(motif.length_steps)
        start = int(round(float(position) * (SAMPLES_PER_DAY - length)))
        start = max(0, min(start, SAMPLES_PER_DAY - length))
        native_match = series[channel, start : start + length].copy()
        plot_match = (
            z_normalise(native_match)
            if motif.normalisation == "z_normalised"
            else native_match
        )
        values = np.asarray(json.loads(motif.shapelet_values), dtype=float)
        records.append(
            {
                "rank": int(motif["rank"]),
                "channel": motif.channel,
                "normalisation": motif.normalisation,
                "length_steps": length,
                "length_minutes": int(motif.length_minutes),
                "distance": float(distance),
                "position_fraction": float(position),
                "best_match_start_step": start,
                "starts_minutes_before_issue": int((SAMPLES_PER_DAY - start) * 5),
                "ends_minutes_before_issue": int((SAMPLES_PER_DAY - (start + length)) * 5),
                "distance_contribution": distance_contribution,
                "position_contribution": position_contribution,
                "total_contribution": distance_contribution + position_contribution,
                "distance_coefficient": float(motif.distance_coefficient),
                "position_coefficient": float(motif.position_coefficient),
                "source_class": int(motif.source_class),
                "shapelet_values": json.dumps(values.tolist()),
                "matched_values": json.dumps(plot_match.astype(float).tolist()),
                "pattern": descriptor(values),
            }
        )
    return pd.DataFrame(records)


def evidence_statement(item: pd.Series) -> str:
    """State whether distance evidence is similarity or dissimilarity.

    A large distance can support SEP when the reference is NSEP-like. Calling
    every minimum-distance segment a similar ``match`` would be misleading.
    """
    distance = float(item.distance_contribution)
    position = float(item.position_contribution)
    if abs(distance) < abs(position):
        return f"match timing; pushes {'SEP' if position > 0 else 'NSEP'}"
    if distance > 0:
        relation = "closer than typical" if float(item.distance_coefficient) < 0 else "farther than typical"
    else:
        relation = "farther than typical" if float(item.distance_coefficient) < 0 else "closer than typical"
    return f"{relation}; pushes {'SEP' if distance > 0 else 'NSEP'}"


def select_for_decision(contributions: pd.DataFrame, prediction: int, top: int) -> pd.DataFrame:
    """Show evidence pointing in the model's predicted direction, not merely magnitude."""
    result = (
        contributions.nlargest(top, "total_contribution")
        if prediction == 1
        else contributions.nsmallest(top, "total_contribution")
    )
    return result.reset_index(drop=True)


def select_direct_patterns(
    contributions: pd.DataFrame, prediction: int, top: int
) -> pd.DataFrame:
    """Select evidence produced by a closer-than-typical reference match.

    This is a communication-oriented subset, not a replacement for the full
    additive explanation. A positive distance coefficient means larger
    distance moves the score toward SEP; a negative coefficient means smaller
    distance moves it toward SEP. The analogous signs hold for NSEP.
    """
    if prediction == 1:
        candidates = contributions[
            (contributions.total_contribution > 0)
            & (contributions.distance_contribution > 0)
            & (contributions.distance_coefficient < 0)
        ]
        selected = candidates.nlargest(top, "total_contribution")
    else:
        candidates = contributions[
            (contributions.total_contribution < 0)
            & (contributions.distance_contribution < 0)
            & (contributions.distance_coefficient > 0)
        ]
        selected = candidates.nsmallest(top, "total_contribution")
    if len(selected) < top:
        raise ValueError(
            f"Only {len(selected)} direct similarity patterns support this {('SEP' if prediction else 'NSEP')} "
            f"decision in this fold; reduce --top."
        )
    return selected.reset_index(drop=True)


def raw_match(series: np.ndarray, item: pd.Series) -> np.ndarray:
    channel = CHANNEL_INDEX[item.channel]
    start = int(item.best_match_start_step)
    return series[channel, start : start + int(item.length_steps)]


def render_direct_pattern_card(
    raw_x: np.ndarray,
    case: pd.Series,
    selected: pd.DataFrame,
    destination: Path,
) -> dict[str, object]:
    """Minimal presentation figure containing only direct similarity patterns."""
    source_row = int(case.source_window_row)
    score = float(case.ridge_decision_score)
    actual = "SEP" if int(case.target_label) else "NSEP"
    predicted = "SEP" if int(case.prediction_sep) else "NSEP"
    time_minutes = np.arange(-24 * 60, 0, 5)
    proton = raw_x[source_row, :SAMPLES_PER_DAY]
    figure = plt.figure(figsize=(16, 9), constrained_layout=True)
    grid = GridSpec(3, 2, figure=figure, height_ratios=(1.15, 1.15, 1.0))
    raw_axis = figure.add_subplot(grid[:2, :])
    pattern_axes = [figure.add_subplot(grid[2, number]) for number in range(len(selected))]
    colours = {int(row["rank"]): plt.cm.tab10(number) for number, (_, row) in enumerate(selected.iterrows())}

    raw_axis.plot(time_minutes, proton, color="#273444", linewidth=1.35)
    for number, (_, item) in enumerate(selected.iterrows(), start=1):
        start = int(item.best_match_start_step)
        end = start + int(item.length_steps) - 1
        colour = colours[int(item["rank"])]
        raw_axis.axvspan(time_minutes[start], time_minutes[end], color=colour, alpha=0.18)
        raw_axis.plot(time_minutes[start : end + 1], proton[start : end + 1], color=colour, linewidth=3)
        raw_axis.text(
            time_minutes[(start + end) // 2], 0.93, f"P{number}",
            transform=raw_axis.get_xaxis_transform(), ha="center", va="top", color=colour,
            fontsize=10, fontweight="bold",
            bbox={"boxstyle": "circle,pad=0.25", "facecolor": "white", "edgecolor": colour},
        )
    raw_axis.set_title("Held-out 24-hour proton-flux input", loc="left", fontsize=13, fontweight="bold")
    raw_axis.set_ylabel("Proton flux (log)")
    raw_axis.set_xlabel("Time before forecast issue (hours)")
    raw_axis.set_xticks(np.arange(-24 * 60, 1, 240))
    raw_axis.set_xticklabels([str(value) for value in range(-24, 1, 4)])
    raw_axis.grid(alpha=0.15)
    raw_axis.spines[["top", "right"]].set_visible(False)

    for number, (axis, (_, item)) in enumerate(zip(pattern_axes, selected.iterrows()), start=1):
        reference = np.asarray(json.loads(item.shapelet_values), dtype=float)
        matched = np.asarray(json.loads(item.matched_values), dtype=float)
        minutes = np.arange(len(reference)) * 5
        colour = colours[int(item["rank"])]
        axis.plot(minutes, reference, color=colour, linewidth=2.5, label="Training reference")
        axis.plot(minutes, matched, color="#273444", linewidth=1.5, linestyle="--", label="Held-out segment")
        axis.set_title(
            f"P{number} | Proton flux | {item.length_minutes} min | "
            f"{item.starts_minutes_before_issue / 60:.1f}–{item.ends_minutes_before_issue / 60:.1f} h before issue | "
            f"{item.total_contribution:+.2f}",
            loc="left", fontsize=9.5, fontweight="bold",
        )
        axis.set_xlabel("Minutes within pattern")
        axis.grid(alpha=0.15)
        axis.spines[["top", "right"]].set_visible(False)
        if number == 1:
            axis.legend(loc="best", fontsize=8, frameon=False)
    figure.suptitle(
        f"Direct proton-pattern evidence | Actual: {actual} | Predicted: {predicted} | Score: {score:+.3f}",
        fontsize=16, fontweight="bold",
    )
    figure.savefig(destination, dpi=220, bbox_inches="tight")
    plt.close(figure)
    return {
        "case_type": "direct_patterns",
        "source_window_row": source_row,
        "actual": actual,
        "predicted": predicted,
        "ridge_decision_score": score,
        "image": destination.name,
    }


def render_card(
    raw_x: np.ndarray,
    case: pd.Series,
    case_type: str,
    pf_missing: int,
    xrs_missing: int,
    contributions: pd.DataFrame,
    selected: pd.DataFrame,
    intercept: float,
    destination: Path,
) -> dict[str, object]:
    source_row = int(case.source_window_row)
    actual = "SEP" if int(case.target_label) else "NSEP"
    predicted = "SEP" if int(case.prediction_sep) else "NSEP"
    score = float(case.ridge_decision_score)
    reconstructed = intercept + float(contributions.total_contribution.sum())
    reconstruction_error = reconstructed - score
    abs_by_channel = contributions.assign(abs_contribution=contributions.total_contribution.abs()).groupby(
        "channel"
    ).abs_contribution.sum()
    total_abs = float(abs_by_channel.sum())
    pf_share = float(abs_by_channel.get("log_proton_flux", 0.0) / total_abs) if total_abs else np.nan
    xrs_share = float(abs_by_channel.get("log_xrsb", 0.0) / total_abs) if total_abs else np.nan

    time_minutes = np.arange(-24 * 60, 0, 5)
    raw_series = np.stack(
        [raw_x[source_row, :SAMPLES_PER_DAY], raw_x[source_row, SAMPLES_PER_DAY:]]
    )
    # The deliberately restrained layout is for a presentation slide: one
    # story, limited annotations, and no small tables crammed into the plot.
    n_selected = len(selected)
    n_motif_rows = (n_selected + 1) // 2
    # The raw input is deliberately full width. It lets the audience see the
    # entire 24-hour evolution before looking at short reference snippets.
    has_summary_row = n_selected % 2 == 0
    total_rows = 4 + n_motif_rows + int(has_summary_row)
    figure = plt.figure(
        figsize=(18, max(12.0, 9.0 + 2.25 * n_motif_rows)), constrained_layout=True
    )
    grid = GridSpec(total_rows, 2, figure=figure, height_ratios=([1.0] * total_rows))
    proton_axis = figure.add_subplot(grid[:2, :])
    xrs_axis = figure.add_subplot(grid[2:4, :], sharex=proton_axis)
    motif_axes = [
        figure.add_subplot(grid[4 + number // 2, number % 2])
        for number in range(n_selected)
    ]
    if has_summary_row:
        text_axis = figure.add_subplot(grid[-1, :])
    else:
        text_axis = figure.add_subplot(grid[4 + n_motif_rows - 1, 1])

    colour_map = {int(rank): plt.cm.tab10(number % 10) for number, rank in enumerate(selected["rank"])}
    for channel, (axis, channel_name) in enumerate(
        ((proton_axis, "log_proton_flux"), (xrs_axis, "log_xrsb"))
    ):
        axis.plot(time_minutes, raw_series[channel], color="#273444", linewidth=1.25)
        channel_items = selected[selected.channel == channel_name].reset_index(drop=True)
        for lane, (_, item) in enumerate(channel_items.iterrows()):
            start = int(item.best_match_start_step)
            end = start + int(item.length_steps) - 1
            colour = colour_map[int(item["rank"])]
            axis.axvspan(time_minutes[start], time_minutes[end], color=colour, alpha=0.16)
            axis.plot(time_minutes[start : end + 1], raw_series[channel, start : end + 1], color=colour, linewidth=2.7)
            axis.text(
                time_minutes[(start + end) // 2], 0.94 - lane * 0.10,
                f"S{list(selected['rank']).index(item['rank']) + 1}",
                transform=axis.get_xaxis_transform(), ha="center", va="top", fontsize=9,
                fontweight="bold", color=colour,
                bbox={"boxstyle": "circle,pad=0.25", "facecolor": "white", "edgecolor": colour, "linewidth": 1.1},
            )
        axis.set_ylabel("Proton flux (log)" if channel == 0 else "XRS-B flux (log)")
        axis.grid(alpha=0.14, linewidth=0.7)
        axis.spines[["top", "right"]].set_visible(False)
    proton_axis.set_title("Held-out 24-hour input window", loc="left", fontsize=12, fontweight="bold")
    proton_axis.text(
        1.0, 1.02, "Coloured intervals = closest matches to S1–S3",
        transform=proton_axis.transAxes, ha="right", va="bottom", fontsize=8.5, color="0.35",
    )
    proton_axis.texts[-1].set_text(
        f"Coloured intervals = closest reference segments for S1–S{n_selected}"
    )
    xrs_axis.set_xlabel("Time before forecast issue (hours)")
    xrs_axis.set_xticks(np.arange(-24 * 60, 1, 240))
    xrs_axis.set_xticklabels([str(value) for value in range(-24, 1, 4)])

    for axis, (_, item) in zip(motif_axes, selected.iterrows()):
        motif = np.asarray(json.loads(item.shapelet_values), dtype=float)
        matched = np.asarray(json.loads(item.matched_values), dtype=float)
        minutes = np.arange(len(motif)) * 5
        colour = colour_map[int(item["rank"])]
        axis.plot(minutes, motif, color=colour, linewidth=2.5, label="Training shapelet")
        axis.plot(minutes, matched, color="#273444", linewidth=1.45, linestyle="--", label="Test-window match")
        direction = "pushes SEP" if item.total_contribution > 0 else "pushes NSEP"
        reference = "SEP" if int(item.source_class) else "NSEP"
        axis.set_title(
            f"S{list(selected['rank']).index(item['rank']) + 1}  |  "
            f"{'Proton' if item.channel == 'log_proton_flux' else 'XRS-B'}  |  "
            f"{item.length_minutes} min  |  {reference} reference  |  {item.total_contribution:+.2f}\n"
            f"{item.pattern.capitalize()}; {item.evidence_statement}; "
            f"closest segment {item.starts_minutes_before_issue / 60:.1f}–{item.ends_minutes_before_issue / 60:.1f} h before issue",
            loc="left", fontsize=9.2, fontweight="bold",
        )
        axis.text(
            0.0, -0.30,
            f"Closest match: {item.starts_minutes_before_issue / 60:.1f}–{item.ends_minutes_before_issue / 60:.1f} h before issue  •  "
            f"{direction}  •  {item.normalisation.replace('_', '-')}",
            transform=axis.transAxes, ha="left", va="top", fontsize=7.8, color="0.35", visible=False,
        )
        axis.grid(alpha=0.14, linewidth=0.7)
        axis.spines[["top", "right"]].set_visible(False)
    for number, axis in enumerate(motif_axes):
        if number // 2 < n_motif_rows - 1:
            axis.tick_params(labelbottom=False)
        else:
            axis.set_xlabel("Minutes within reference snippet")

    text_axis.axis("off")
    decision_word = "SEP" if score >= 0 else "NSEP"
    text_axis.text(0.02, 0.92, "Prediction", va="top", ha="left", fontsize=11, fontweight="bold")
    text_axis.text(
        0.02, 0.71,
        f"Actual  {actual}\nPredicted  {predicted}\nScore  {score:+.3f}   ({decision_word} if score ≥ 0)",
        va="top", ha="left", fontsize=10.4,
    )
    text_axis.text(0.52, 0.92, "Faithfulness", va="top", ha="left", fontsize=11, fontweight="bold")
    text_axis.text(
        0.52, 0.71,
        f"Score reconstruction error\n{reconstruction_error:+.2e}\n\n"
        f"Evidence share: PF {pf_share:.0%}  |  XRS-B {xrs_share:.0%}",
        va="top", ha="left", fontsize=10.4,
    )
    text_axis.text(
        0.02, 0.12,
        "Interpretation: the highlighted intervals are the model's strongest evidence for this decision.\n"
        "They are not, by themselves, proof of a physical causal mechanism.",
        va="bottom", ha="left", fontsize=8.4, color="0.35",
    )
    figure.suptitle(
        f"Random Shapelets + Ridge  |  Why this held-out window was classified {predicted}",
        fontsize=16, fontweight="bold",
    )
    figure.savefig(destination, dpi=220, bbox_inches="tight")
    plt.close(figure)
    return {
        "case_type": case_type,
        "source_window_row": source_row,
        "window_begin": case.window_begin,
        "window_end": case.window_end,
        "actual": actual,
        "predicted": predicted,
        "ridge_decision_score": score,
        "reconstructed_score": reconstructed,
        "reconstruction_error": reconstruction_error,
        "proton_absolute_contribution_share": pf_share,
        "xrs_absolute_contribution_share": xrs_share,
        "pf_missing": pf_missing,
        "xrs_missing": xrs_missing,
        "image": destination.name,
    }


def main() -> None:
    args = arguments()
    if not 0 <= args.max_missing_fraction <= 1:
        raise ValueError("--max-missing-fraction must be in [0, 1].")
    if args.top > 5:
        raise ValueError("This case-card layout supports at most five shapelets. Use --top 5 or fewer.")
    if args.display_mode == "direct_patterns" and args.top > 2:
        raise ValueError("The simplified direct-pattern card supports one or two patterns. Use --top 2.")
    args.data_root = args.data_root.expanduser().resolve()
    args.cv_dir = args.cv_dir.expanduser().resolve()
    output = (args.output_dir or args.cv_dir / f"presentation_case_cards_fold_{args.fold}").expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)

    motifs = pd.read_csv(args.cv_dir / f"shapelets_fold_{args.fold}.csv")
    predictions = pd.read_csv(args.cv_dir / "oof_predictions.csv")
    predictions = predictions[predictions.fold == args.fold].copy()
    preprocess = np.load(args.cv_dir / f"preprocessing_fold_{args.fold}.npz")
    windows = read_windows(args.data_root)
    raw_x, _ = make_raw_features(args.data_root, windows)
    case, pf_missing, xrs_missing = choose_case(
        predictions, raw_x, args.case_type, args.max_missing_fraction
    )
    series = imputed_test_tensor(raw_x, int(case.source_window_row), preprocess["imputer_statistics"])
    contributions = all_contributions(series, motifs)
    if args.display_mode == "direct_patterns":
        selected = select_direct_patterns(contributions, int(case.prediction_sep), args.top)
        image = output / f"case_{args.case_type}_direct_proton_patterns.png"
        summary = render_direct_pattern_card(raw_x, case, selected, image)
        selected_path = output / f"case_{args.case_type}_direct_pattern_selection.csv"
        summary_path = output / f"case_{args.case_type}_direct_pattern_summary.csv"
    else:
        selected = select_for_decision(contributions, int(case.prediction_sep), args.top)
        selected = selected.copy()
        selected["evidence_statement"] = selected.apply(evidence_statement, axis=1)
        image = output / f"case_{args.case_type}_random_shapelet_ridge_card.png"
        summary = render_card(
            raw_x, case, args.case_type, pf_missing, xrs_missing, contributions, selected,
            float(np.asarray(preprocess["ridge_intercept"]).ravel()[0]), image,
        )
        selected_path = output / f"case_{args.case_type}_displayed_shapelets.csv"
        summary_path = output / f"case_{args.case_type}_faithfulness_summary.csv"
    contributions.to_csv(output / f"case_{args.case_type}_all_shapelet_contributions.csv", index=False)
    selected.to_csv(selected_path, index=False)
    pd.DataFrame([summary]).to_csv(summary_path, index=False)
    print(f"Wrote {image}")
    print(f"Wrote {output / f'case_{args.case_type}_all_shapelet_contributions.csv'}")
    print(f"Wrote {selected_path}")
    print(pd.Series(summary).to_string())


if __name__ == "__main__":
    main()
