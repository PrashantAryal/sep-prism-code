#!/usr/bin/env python3
"""Make four uncluttered presentation figures for Random Shapelets + Ridge.

Every plotted shapelet is a real segment mined from the corresponding fold's
training partition.  The displayed case is a held-out window from that fold.
The final counterfactual panel distinguishes raw-window occlusion sensitivity
from exact model-feature ablation; neither is presented as physical causality.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plot_random_shapelet_case_card import all_contributions
from plot_random_shapelet_cv import CHANNEL_INDEX, CHANNEL_LABEL, choose_case, imputed_test_tensor
from run_experiments import SAMPLES_PER_DAY, make_raw_features, read_windows


SEP_RED = "#C73E3A"
NSEP_BLUE = "#277DA1"
INK = "#243447"
GRID = "#D9E1E8"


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
    parser.add_argument("--case-type", choices=("TP", "TN", "FP", "FN"), default="TP")
    parser.add_argument(
        "--gallery-per-class", type=positive_int, default=2,
        help="Retained for command compatibility; the presentation gallery uses one reference per evidence/normalisation group.",
    )
    parser.add_argument("--top-case-patterns", type=positive_int, default=3)
    parser.add_argument("--max-missing-fraction", type=float, default=0.0)
    parser.add_argument("--counterfactual-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args()


def clean_axis(axis: plt.Axes) -> None:
    axis.grid(axis="y", color=GRID, linewidth=0.8, alpha=0.8)
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.tick_params(axis="y", length=0)


def save(figure: plt.Figure, destination: Path) -> None:
    figure.savefig(destination, dpi=260, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def representative_shapelets(motifs: pd.DataFrame) -> pd.DataFrame:
    """Select one strongest shapelet per association/normalisation group.

    This rule deliberately avoids displaying four near-identical raw-level
    patterns while retaining a clear coefficient-based selection criterion.
    """
    groups = [
        ("SEP_supporting_when_close", "raw_level"),
        ("SEP_supporting_when_close", "z_normalised"),
        ("NSEP_supporting_when_close", "raw_level"),
        ("NSEP_supporting_when_close", "z_normalised"),
    ]
    rows = []
    for association, normalisation in groups:
        candidates = motifs[
            (motifs.distance_association == association) & (motifs.normalisation == normalisation)
        ]
        if not candidates.empty:
            rows.append(candidates.nlargest(1, "absolute_distance_coefficient"))
    return pd.concat(rows, ignore_index=True)


def plot_global_gallery(motifs: pd.DataFrame, destination: Path) -> pd.DataFrame:
    """Four diverse but coefficient-selected training shapelets for the presentation."""
    selected = representative_shapelets(motifs)
    columns = 2
    rows = int(np.ceil(len(selected) / columns))
    figure, axes = plt.subplots(rows, columns, figsize=(13, 3.5 * rows), squeeze=False)
    for axis, (_, motif) in zip(axes.ravel(), selected.iterrows()):
        values = np.asarray(json.loads(motif.shapelet_values), dtype=float)
        is_sep = motif.distance_association == "SEP_supporting_when_close"
        colour = SEP_RED if is_sep else NSEP_BLUE
        association = "SEP-supporting when close" if is_sep else "NSEP-supporting when close"
        reference = "SEP" if int(motif.source_class) else "NSEP"
        axis.plot(np.arange(len(values)) * 5, values, color=colour, linewidth=2.4)
        axis.axhline(0, color="0.75", linewidth=0.8)
        axis.set_title(
            f"S{int(motif['rank'])}  |  {association}\n"
            f"{CHANNEL_LABEL[motif['channel']]}  •  {int(motif.length_minutes)} min  •  {reference} training window",
            loc="left", fontsize=10.5, fontweight="bold", color=INK,
        )
        axis.set_xlabel("Minutes within pattern")
        axis.set_ylabel("z-normalised flux" if motif.normalisation == "z_normalised" else "log flux")
        axis.grid(color=GRID, linewidth=0.8, alpha=0.8)
        axis.spines[["top", "right"]].set_visible(False)
    for axis in axes.ravel()[len(selected):]:
        axis.axis("off")
    figure.suptitle("Global shapelet gallery", x=0.03, ha="left", fontsize=17, fontweight="bold", color=INK)
    figure.text(
        0.03, 0.01,
        "One strongest real training reference is shown for each SEP/NSEP-supporting × raw/z-normalised group.",
        fontsize=9.5, color="0.35",
    )
    figure.tight_layout(rect=(0, 0.05, 1, 0.94))
    save(figure, destination)
    return selected


def compact_title(motif: pd.Series) -> str:
    channel = "PF" if motif.channel == "log_proton_flux" else "XRS-B"
    normalisation = "raw" if motif.normalisation == "raw_level" else "z"
    return f"S{int(motif['rank'])} · {channel} · {int(motif.length_minutes)}m · {normalisation}"


def plot_exploration_grid(
    motifs: pd.DataFrame,
    destination: Path,
    title: str,
    subtitle: str,
    columns: int = 5,
) -> None:
    """Compact high-resolution sheet for inspection, not a primary presentation slide."""
    rows = int(np.ceil(len(motifs) / columns))
    figure, axes = plt.subplots(rows, columns, figsize=(17, 3.0 * rows), squeeze=False)
    for axis, (_, motif) in zip(axes.ravel(), motifs.iterrows()):
        values = np.asarray(json.loads(motif.shapelet_values), dtype=float)
        colour = SEP_RED if motif.distance_association == "SEP_supporting_when_close" else NSEP_BLUE
        axis.plot(np.arange(len(values)) * 5, values, color=colour, linewidth=1.9)
        axis.axhline(0, color="0.75", linewidth=0.7)
        axis.set_title(compact_title(motif), loc="left", fontsize=9.2, fontweight="bold", color=INK)
        axis.grid(color=GRID, linewidth=0.65, alpha=0.75)
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(labelsize=8)
    for axis in axes.ravel()[len(motifs):]:
        axis.axis("off")
    figure.suptitle(title, x=0.03, ha="left", fontsize=16, fontweight="bold", color=INK)
    figure.text(0.03, 0.01, subtitle, fontsize=9.2, color="0.35")
    figure.tight_layout(rect=(0, 0.05, 1, 0.93))
    save(figure, destination)


def select_diverse_sep_examples(motifs: pd.DataFrame, count: int = 5) -> pd.DataFrame:
    """Greedily cover channel/normalisation/length combinations by coefficient strength."""
    candidates = motifs[motifs.distance_association == "SEP_supporting_when_close"].sort_values(
        "absolute_distance_coefficient", ascending=False
    )
    selected: list[pd.Series] = []
    covered: set[tuple[str, str, int]] = set()
    for _, motif in candidates.iterrows():
        key = (str(motif.channel), str(motif.normalisation), int(motif.length_minutes))
        if key not in covered:
            selected.append(motif)
            covered.add(key)
        if len(selected) == count:
            break
    if len(selected) < count:
        used = {int(row["rank"]) for row in selected}
        for _, motif in candidates.iterrows():
            if int(motif["rank"]) not in used:
                selected.append(motif)
            if len(selected) == count:
                break
    return pd.DataFrame(selected)


def select_low_variation_nsep(motifs: pd.DataFrame, count: int = 5) -> pd.DataFrame:
    """Find influential raw-level NSEP references with low within-pattern variation."""
    candidates = motifs[
        (motifs.distance_association == "NSEP_supporting_when_close")
        & (motifs.normalisation == "raw_level")
    ].nlargest(min(100, len(motifs)), "absolute_distance_coefficient").copy()
    candidates["within_pattern_std"] = candidates.shapelet_values.map(
        lambda value: float(np.std(np.asarray(json.loads(value), dtype=float)))
    )
    return candidates.nsmallest(count, "within_pattern_std")


def supporting_patterns(contributions: pd.DataFrame, prediction_sep: int, count: int) -> pd.DataFrame:
    if prediction_sep:
        selected = contributions[contributions.total_contribution > 0].nlargest(count, "total_contribution")
    else:
        selected = contributions[contributions.total_contribution < 0].nsmallest(count, "total_contribution")
    if len(selected) < count:
        selected = contributions.reindex(contributions.total_contribution.abs().nlargest(count).index)
    return selected.reset_index(drop=True)


def primary_references(motifs: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Return one strong SEP and one quiet NSEP real training reference.

    Both displayed references use raw-level flux so their highlighted interval
    can be overlaid directly on its complete 24-hour source window.  The NSEP
    reference is deliberately selected for low variation (quiet conditions),
    rather than merely for the largest coefficient.
    """
    sep_candidates = motifs[
        (motifs.distance_association == "SEP_supporting_when_close")
        & (motifs.normalisation == "raw_level")
        & (motifs.source_class == 1)
    ]
    if sep_candidates.empty:
        raise ValueError("No raw-level SEP-supporting training shapelet was found.")
    sep = sep_candidates.nlargest(1, "absolute_distance_coefficient").iloc[0]

    nsep_candidates = motifs[
        (motifs.distance_association == "NSEP_supporting_when_close")
        & (motifs.normalisation == "raw_level")
        & (motifs.source_class == 0)
    ].nlargest(min(100, len(motifs)), "absolute_distance_coefficient").copy()
    if nsep_candidates.empty:
        raise ValueError("No raw-level NSEP-supporting training shapelet was found.")
    nsep_candidates["within_pattern_std"] = nsep_candidates.shapelet_values.map(
        lambda value: float(np.std(np.asarray(json.loads(value), dtype=float)))
    )
    nsep = nsep_candidates.nsmallest(1, "within_pattern_std").iloc[0]
    return sep, nsep


def plot_training_reference(
    axis: plt.Axes,
    raw_x: np.ndarray,
    motif: pd.Series,
    colour: str,
    panel_label: str,
    evidence_label: str,
) -> None:
    """Plot a real shapelet in context of its complete training window."""
    row = int(motif.source_row)
    channel = str(motif.channel)
    channel_index = CHANNEL_INDEX[channel]
    series = raw_x[row, channel_index * SAMPLES_PER_DAY : (channel_index + 1) * SAMPLES_PER_DAY]
    minutes = np.arange(-24 * 60, 0, 5)
    start = int(motif.start_position)
    end = min(start + int(motif.length_steps) - 1, SAMPLES_PER_DAY - 1)

    axis.plot(minutes / 60, series, color=INK, linewidth=1.05, alpha=0.92)
    axis.axvspan(minutes[start] / 60, minutes[end] / 60, color=colour, alpha=0.20)
    axis.plot(minutes[start : end + 1] / 60, series[start : end + 1], color=colour, linewidth=3.0)
    axis.set_xlim(-24, 0)
    axis.set_xticks(np.arange(-24, 1, 6))
    axis.set_xlabel("Hours before forecast issue")
    axis.set_ylabel("log proton flux" if channel == "log_proton_flux" else "log XRS-B flux")
    axis.grid(color=GRID, linewidth=0.75, alpha=0.8)
    axis.spines[["top", "right"]].set_visible(False)
    axis.set_title(
        f"{panel_label}  {evidence_label}\n"
        f"S{int(motif['rank'])}: {CHANNEL_LABEL[channel]}, {int(motif.length_minutes)} min reference",
        loc="left", fontsize=11.5, fontweight="bold", color=INK,
    )
    axis.text(
        (minutes[start] + minutes[end]) / 120,
        0.90,
        "shapelet",
        transform=axis.get_xaxis_transform(), ha="center", va="top", fontsize=8.8, fontweight="bold",
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "edgecolor": colour},
    )


def draw_heldout_window(
    axes: list[plt.Axes],
    raw_x: np.ndarray,
    case: pd.Series,
    selected: pd.DataFrame,
    panel_label: str | None = None,
) -> None:
    """Draw the two-channel held-out window without creating a separate figure."""
    source_row = int(case.source_window_row)
    raw = np.stack([raw_x[source_row, :SAMPLES_PER_DAY], raw_x[source_row, SAMPLES_PER_DAY:]])
    minutes = np.arange(-24 * 60, 0, 5)
    labels = ("Proton flux (log)", "XRS-B flux (log)")
    channels = ("log_proton_flux", "log_xrsb")
    colours = ["#F4A261", "#2A9D8F", "#8E5EA2"]
    for channel, axis in enumerate(axes):
        axis.plot(minutes / 60, raw[channel], color=INK, linewidth=1.15)
        matched = selected[selected.channel == channels[channel]]
        for number, (_, item) in enumerate(matched.iterrows()):
            start = int(item.best_match_start_step)
            end = min(start + int(item.length_steps) - 1, SAMPLES_PER_DAY - 1)
            colour = colours[int(item["display_number"]) - 1]
            axis.axvspan(minutes[start] / 60, minutes[end] / 60, color=colour, alpha=0.25)
            axis.plot(minutes[start : end + 1] / 60, raw[channel, start : end + 1], color=colour, linewidth=2.8)
            axis.text(
                (minutes[start] + minutes[end]) / 120,
                0.91 - number * 0.12,
                f"P{int(item['display_number'])}",
                transform=axis.get_xaxis_transform(), ha="center", va="top", fontsize=8.8, fontweight="bold",
                bbox={"boxstyle": "circle,pad=0.25", "facecolor": "white", "edgecolor": colour},
            )
        axis.set_ylabel(labels[channel])
        axis.set_xlim(-24, 0)
        axis.set_xticks(np.arange(-24, 1, 4))
        axis.grid(color=GRID, linewidth=0.75, alpha=0.8)
        axis.spines[["top", "right"]].set_visible(False)
    axes[-1].set_xlabel("Hours before forecast issue")
    if panel_label:
        actual = "SEP" if int(case.target_label) else "NSEP"
        predicted = "SEP" if int(case.prediction_sep) else "NSEP"
        axes[0].set_title(
            f"{panel_label}  Held-out 24-hour SEP case  |  Actual: {actual}; predicted: {predicted}; score: {float(case.ridge_decision_score):+.2f}",
            loc="left", fontsize=11.5, fontweight="bold", color=INK,
        )


def draw_contributions(axis: plt.Axes, case: pd.Series, selected: pd.DataFrame, panel_label: str) -> None:
    """Draw local Ridge evidence without creating a separate figure."""
    table = selected.sort_values("total_contribution").copy()
    labels = [
        f"P{int(row.display_number)}  {'PF' if row.channel == 'log_proton_flux' else 'XRS-B'}  {int(row.length_minutes)}m"
        for _, row in table.iterrows()
    ]
    colours = [SEP_RED if value > 0 else NSEP_BLUE for value in table.total_contribution]
    axis.barh(labels, table.total_contribution, color=colours, height=0.58)
    axis.axvline(0, color=INK, linewidth=1.0)
    for y, value in enumerate(table.total_contribution):
        axis.text(value + (0.003 if value >= 0 else -0.003), y, f"{value:+.3f}",
                  va="center", ha="left" if value >= 0 else "right", fontsize=9, color=INK)
    clean_axis(axis)
    axis.set_xlabel("Contribution to SEP decision score")
    axis.set_title(f"{panel_label}  Local evidence", loc="left", fontsize=11.5, fontweight="bold", color=INK)


def draw_faithfulness(
    axis: plt.Axes,
    ablation: pd.DataFrame,
    original_score: float,
    panel_label: str,
) -> None:
    """Show the exact additive-feature ablation trajectory in one compact panel."""
    x = np.arange(0, len(ablation) + 1)
    y = np.r_[original_score, ablation.score_after_ablation.to_numpy(dtype=float)]
    axis.plot(x, y, marker="o", markersize=3.3, color=SEP_RED, linewidth=2.0)
    axis.axhline(0, color=INK, linewidth=1.0)
    flipped = ablation.index[ablation.decision_flipped]
    if len(flipped):
        order = int(ablation.loc[flipped[0], "ablation_order"])
        score = float(ablation.loc[flipped[0], "score_after_ablation"])
        axis.scatter([order], [score], s=55, color=NSEP_BLUE, zorder=3)
        axis.annotate("decision flips", xy=(order, score), xytext=(order * 0.52, max(y) * 0.70),
                      arrowprops={"arrowstyle": "->", "color": "0.35"}, fontsize=8.8, color=INK)
    axis.set_xlabel("Supporting shapelet features neutralised")
    axis.set_ylabel("Ridge score")
    clean_axis(axis)
    axis.set_title(f"{panel_label}  Faithfulness check", loc="left", fontsize=11.5, fontweight="bold", color=INK)


def plot_main_shapelet_story(
    raw_x: np.ndarray,
    motifs: pd.DataFrame,
    case: pd.Series,
    selected: pd.DataFrame,
    ablation: pd.DataFrame,
    destination: Path,
) -> pd.DataFrame:
    """Create the concise A--E presentation figure used in the talk/paper."""
    sep_reference, nsep_reference = primary_references(motifs)
    figure = plt.figure(figsize=(17.5, 17.0))
    grid = figure.add_gridspec(4, 2, height_ratios=(1.1, 1.05, 1.05, 0.95), hspace=0.62, wspace=0.28)

    plot_training_reference(
        figure.add_subplot(grid[0, 0]), raw_x, sep_reference, SEP_RED,
        "A", "SEP-supporting real training shapelet",
    )
    plot_training_reference(
        figure.add_subplot(grid[0, 1]), raw_x, nsep_reference, NSEP_BLUE,
        "B", "Quiet NSEP real training shapelet",
    )
    heldout_grid = grid[1:3, :].subgridspec(2, 1, hspace=0.10)
    draw_heldout_window(
        [figure.add_subplot(heldout_grid[0]), figure.add_subplot(heldout_grid[1])],
        raw_x, case, selected, panel_label="C",
    )
    draw_contributions(figure.add_subplot(grid[3, 0]), case, selected, panel_label="D")
    draw_faithfulness(figure.add_subplot(grid[3, 1]), ablation, float(case.ridge_decision_score), panel_label="E")

    figure.suptitle("Shapelet-based explanation of one held-out SEP prediction", x=0.02, ha="left",
                     fontsize=18, fontweight="bold", color=INK)
    figure.text(
        0.02, 0.012,
        "A--B: real training-mined references. C: real held-out input. D: exact linear-model contributions. "
        "E: exact Ridge feature-ablation test; it measures model faithfulness, not physical causality.",
        fontsize=9.2, color="0.35",
    )
    figure.tight_layout(rect=(0, 0.035, 1, 0.97))
    save(figure, destination)
    return pd.DataFrame([sep_reference, nsep_reference])


def plot_heldout_window(
    raw_x: np.ndarray,
    case: pd.Series,
    selected: pd.DataFrame,
    destination: Path,
) -> None:
    source_row = int(case.source_window_row)
    raw = np.stack([raw_x[source_row, :SAMPLES_PER_DAY], raw_x[source_row, SAMPLES_PER_DAY:]])
    minutes = np.arange(-24 * 60, 0, 5)
    labels = ("Proton flux (log)", "XRS-B flux (log)")
    channels = ("log_proton_flux", "log_xrsb")
    colours = ["#F4A261", "#2A9D8F", "#8E5EA2"]
    figure, axes = plt.subplots(2, 1, figsize=(14, 6.5), sharex=True)
    for channel, axis in enumerate(axes):
        axis.plot(minutes / 60, raw[channel], color=INK, linewidth=1.2)
        matched = selected[selected.channel == channels[channel]]
        for number, (_, item) in enumerate(matched.iterrows()):
            start = int(item.best_match_start_step)
            end = min(start + int(item.length_steps) - 1, SAMPLES_PER_DAY - 1)
            colour = colours[int(item["display_number"]) - 1]
            axis.axvspan(minutes[start] / 60, minutes[end] / 60, color=colour, alpha=0.25)
            axis.plot(minutes[start : end + 1] / 60, raw[channel, start : end + 1], color=colour, linewidth=2.8)
            axis.text(
                (minutes[start] + minutes[end]) / 120,
                0.91 - number * 0.12,
                f"P{int(item['display_number'])}",
                transform=axis.get_xaxis_transform(), ha="center", va="top", fontsize=9, fontweight="bold",
                bbox={"boxstyle": "circle,pad=0.25", "facecolor": "white", "edgecolor": colour},
            )
        axis.set_ylabel(labels[channel])
        axis.grid(color=GRID, linewidth=0.8, alpha=0.8)
        axis.spines[["top", "right"]].set_visible(False)
    actual = "SEP" if int(case.target_label) else "NSEP"
    predicted = "SEP" if int(case.prediction_sep) else "NSEP"
    axes[-1].set_xlabel("Hours before forecast issue")
    axes[-1].set_xlim(-24, 0)
    axes[-1].set_xticks(np.arange(-24, 1, 4))
    figure.suptitle(
        f"Held-out 24-hour input window  |  Actual: {actual}  •  Predicted: {predicted}  •  Ridge score: {float(case.ridge_decision_score):+.2f}",
        x=0.02, ha="left", fontsize=15, fontweight="bold", color=INK,
    )
    figure.text(0.02, 0.01, "P1–P3 mark the strongest model-supported matches in this held-out window.", fontsize=9.5, color="0.35")
    figure.tight_layout(rect=(0, 0.05, 1, 0.93))
    save(figure, destination)


def plot_contributions(case: pd.Series, selected: pd.DataFrame, destination: Path) -> None:
    table = selected.sort_values("total_contribution").copy()
    labels = [
        f"P{int(row.display_number)}  •  {'PF' if row.channel == 'log_proton_flux' else 'XRS-B'}  •  {int(row.length_minutes)} min"
        for _, row in table.iterrows()
    ]
    colours = [SEP_RED if value > 0 else NSEP_BLUE for value in table.total_contribution]
    figure, axis = plt.subplots(figsize=(11, 4.8))
    axis.barh(labels, table.total_contribution, color=colours, height=0.58)
    axis.axvline(0, color=INK, linewidth=1.1)
    for y, value in enumerate(table.total_contribution):
        axis.text(value + (0.003 if value >= 0 else -0.003), y, f"{value:+.3f}",
                  va="center", ha="left" if value >= 0 else "right", fontsize=10, color=INK)
    clean_axis(axis)
    axis.set_xlabel("Signed contribution to the Ridge decision score")
    predicted = "SEP" if int(case.prediction_sep) else "NSEP"
    figure.suptitle(
        f"Why this held-out case was classified {predicted}", x=0.03, ha="left",
        fontsize=16, fontweight="bold", color=INK,
    )
    figure.text(0.03, 0.01, "Red bars push toward SEP; blue bars push toward NSEP. Contributions are exact for the fitted linear Ridge model.", fontsize=9.5, color="0.35")
    figure.tight_layout(rect=(0, 0.07, 1, 0.92))
    save(figure, destination)


def plot_faithfulness(
    ablation: pd.DataFrame,
    occlusion: pd.DataFrame,
    original_score: float,
    destination: Path,
) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(14, 5.2), gridspec_kw={"width_ratios": (1, 1.35)})

    # Raw occlusion has a direct time-interval interpretation, but is a sensitivity test only.
    raw = occlusion.sort_values("score_change").copy()
    labels = [f"S{int(row['rank'])} • {int(row['length_minutes'])} min" for _, row in raw.iterrows()]
    axes[0].barh(labels, raw.score_change, color="#E9C46A", height=0.58)
    axes[0].axvline(0, color=INK, linewidth=1.0)
    axes[0].set_xlabel("Score change after raw-interval occlusion")
    axes[0].set_title("Raw-interval sensitivity", loc="left", fontsize=12, fontweight="bold", color=INK)
    clean_axis(axes[0])

    # Feature ablation is an exact test of the additive Ridge explanation.
    x = np.arange(0, len(ablation) + 1)
    y = np.r_[original_score, ablation.score_after_ablation.to_numpy(dtype=float)]
    axes[1].plot(x, y, marker="o", markersize=3.5, color=SEP_RED, linewidth=2)
    axes[1].axhline(0, color=INK, linewidth=1.1)
    flipped = ablation.index[ablation.decision_flipped]
    if len(flipped):
        order = int(ablation.loc[flipped[0], "ablation_order"])
        score = float(ablation.loc[flipped[0], "score_after_ablation"])
        axes[1].scatter([order], [score], s=68, color=NSEP_BLUE, zorder=3)
        axes[1].annotate(
            f"Decision flips after {order} feature ablations",
            xy=(order, score), xytext=(max(0.4, order * 0.45), max(y) * 0.68),
            arrowprops={"arrowstyle": "->", "color": "0.35"}, fontsize=10, color=INK,
        )
    axes[1].set_xlabel("Supporting shapelet features neutralised")
    axes[1].set_ylabel("Ridge decision score")
    axes[1].set_title("Exact feature-ablation test", loc="left", fontsize=12, fontweight="bold", color=INK)
    clean_axis(axes[1])
    figure.suptitle("Faithfulness check", x=0.03, ha="left", fontsize=16, fontweight="bold", color=INK)
    figure.text(
        0.03, 0.01,
        "Left: raw-interval occlusion is a robustness sensitivity test. Right: feature ablation exactly removes additive Ridge evidence; neither establishes physical causality.",
        fontsize=9.2, color="0.35",
    )
    figure.tight_layout(rect=(0, 0.07, 1, 0.92))
    save(figure, destination)


def main(args: argparse.Namespace | None = None) -> None:
    """Render figures from the CLI or directly from a notebook."""
    if args is None:
        args = arguments()
    if not 0 <= args.max_missing_fraction <= 1:
        raise ValueError("--max-missing-fraction must be in [0, 1].")
    args.data_root = args.data_root.expanduser().resolve()
    args.cv_dir = args.cv_dir.expanduser().resolve()
    counterfactual_dir = (args.counterfactual_dir or args.cv_dir / f"counterfactuals_fold_{args.fold}").expanduser().resolve()
    output = (args.output_dir or args.cv_dir / f"presentation_figures_fold_{args.fold}").expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)

    motifs = pd.read_csv(args.cv_dir / f"shapelets_fold_{args.fold}.csv")
    predictions = pd.read_csv(args.cv_dir / "oof_predictions.csv")
    predictions = predictions[predictions.fold == args.fold].copy()
    preprocess = np.load(args.cv_dir / f"preprocessing_fold_{args.fold}.npz")
    windows = read_windows(args.data_root)
    raw_x, _ = make_raw_features(args.data_root, windows)
    case, _, _ = choose_case(predictions, raw_x, args.case_type, args.max_missing_fraction)
    series = imputed_test_tensor(raw_x, int(case.source_window_row), preprocess["imputer_statistics"])
    contributions = all_contributions(series, motifs)
    selected = supporting_patterns(contributions, int(case.prediction_sep), args.top_case_patterns).copy()
    selected["display_number"] = np.arange(1, len(selected) + 1)

    ablation = pd.read_csv(counterfactual_dir / f"case_{args.case_type}_feature_counterfactual.csv")
    occlusion = pd.read_csv(counterfactual_dir / f"case_{args.case_type}_raw_occlusion_sensitivity.csv")
    primary = plot_main_shapelet_story(
        raw_x, motifs, case, selected, ablation, output / f"00_{args.case_type}_main_shapelet_story.png"
    )
    gallery = plot_global_gallery(motifs, output / "01_global_shapelet_gallery.png")
    plot_heldout_window(raw_x, case, selected, output / f"02_{args.case_type}_heldout_window.png")
    plot_contributions(case, selected, output / f"03_{args.case_type}_local_contributions.png")
    plot_faithfulness(ablation, occlusion, float(case.ridge_decision_score), output / f"04_{args.case_type}_faithfulness.png")

    sep_top10 = motifs[motifs.distance_association == "SEP_supporting_when_close"].nlargest(
        10, "absolute_distance_coefficient"
    )
    nsep_top10 = motifs[motifs.distance_association == "NSEP_supporting_when_close"].nlargest(
        10, "absolute_distance_coefficient"
    )
    top20 = pd.concat([sep_top10, nsep_top10], ignore_index=True)
    plot_exploration_grid(
        top20,
        output / "05_top10_sep_and_nsep_shapelets.png",
        "Exploration sheet: top 10 SEP- and NSEP-supporting shapelets",
        "Selection rule: largest absolute distance coefficient within each evidence direction. This is an exploration sheet, not a primary slide.",
    )
    diverse_sep = select_diverse_sep_examples(motifs, count=5)
    plot_exploration_grid(
        diverse_sep,
        output / "06_diverse_sep_shapelet_examples.png",
        "Exploration sheet: five diverse SEP-supporting shapelets",
        "Selection rule: high coefficient strength while covering different channel, normalisation, and duration combinations.",
    )
    low_variation_nsep = select_low_variation_nsep(motifs, count=5)
    plot_exploration_grid(
        low_variation_nsep,
        output / "07_low_variation_nsep_references.png",
        "Exploration sheet: low-variation NSEP-supporting references",
        "These are low-variation raw-level references among the 100 strongest NSEP-supporting shapelets; they are not evidence of causal absence of SEP.",
    )

    selected.to_csv(output / f"{args.case_type}_displayed_patterns.csv", index=False)
    primary.to_csv(output / "main_story_training_references.csv", index=False)
    gallery.to_csv(output / "global_gallery_shapelets.csv", index=False)
    top20.to_csv(output / "top10_sep_and_nsep_shapelets.csv", index=False)
    diverse_sep.to_csv(output / "diverse_sep_shapelet_examples.csv", index=False)
    low_variation_nsep.to_csv(output / "low_variation_nsep_references.csv", index=False)
    pd.DataFrame([{
        "case_type": args.case_type,
        "source_window_row": int(case.source_window_row),
        "actual": "SEP" if int(case.target_label) else "NSEP",
        "predicted": "SEP" if int(case.prediction_sep) else "NSEP",
        "ridge_decision_score": float(case.ridge_decision_score),
        "figures": "00_main_shapelet_story.png; 01_global_shapelet_gallery.png; 02_heldout_window.png; 03_local_contributions.png; 04_faithfulness.png; 05_top10_sep_and_nsep_shapelets.png; 06_diverse_sep_shapelet_examples.png; 07_low_variation_nsep_references.png",
    }]).to_csv(output / "figure_manifest.csv", index=False)
    print(f"Wrote the A--E main story figure and supporting presentation figures to {output}")


if __name__ == "__main__":
    main()
