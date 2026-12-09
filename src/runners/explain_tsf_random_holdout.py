#!/usr/bin/env python3
"""Create global and local explanations for a saved random-holdout TSF model.

The script does not fit, tune, or evaluate the model.  It only reads a saved
TSF bundle and its existing held-out predictions, then writes explanation
figures for one representative true-positive test case.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from run_experiments import SAMPLES_PER_DAY, make_raw_features, read_windows


CHANNELS = ("Proton flux", "XRS-B flux")
CHANNEL_COLOURS = ("#d95f02", "#1b75a5")


def select_history(flat: np.ndarray, history_steps: int) -> np.ndarray:
    """Retain the most recent history from each original 24-hour channel."""
    if flat.ndim != 2 or flat.shape[1] != 2 * SAMPLES_PER_DAY:
        raise ValueError(f"Expected flattened two-channel 24-hour data; got shape {flat.shape}.")
    proton = flat[:, SAMPLES_PER_DAY - history_steps : SAMPLES_PER_DAY]
    xrs = flat[:, 2 * SAMPLES_PER_DAY - history_steps : 2 * SAMPLES_PER_DAY]
    return np.concatenate([proton, xrs], axis=1).astype(np.float32, copy=False)


def as_channels(flat: np.ndarray) -> np.ndarray:
    if flat.ndim != 2 or flat.shape[1] % 2:
        raise ValueError(f"Expected two equal channels; got shape {flat.shape}.")
    steps = flat.shape[1] // 2
    return np.stack([flat[:, :steps], flat[:, steps:]], axis=1).astype(np.float32)


def model_scores(bundle: dict, raw_x: np.ndarray) -> np.ndarray:
    """Predict TSF SEP probabilities without importing the legacy all-model runner."""
    if bundle.get("name") != "tsf":
        raise ValueError("This explainer accepts only a saved TSF bundle.")
    filled = bundle["imputer"].transform(raw_x).astype(np.float32)
    classifier = bundle["classifier"]
    sep_column = int(np.flatnonzero(np.asarray(classifier.classes_) == 1)[0])
    return classifier.predict_proba(as_channels(filled))[:, sep_column]


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--history-hours", type=int, default=24, choices=(6, 12, 24))
    parser.add_argument(
        "--case-row",
        type=int,
        default=None,
        help="Optional original source_window_row for a held-out true-positive case.",
    )
    parser.add_argument("--top-intervals", type=int, default=3)
    parser.add_argument(
        "--max-cumulative-intervals",
        type=int,
        default=20,
        help="Maximum number of non-overlapping globally important intervals for greedy cumulative masking.",
    )
    parser.add_argument(
        "--scan-all-true-positives",
        action="store_true",
        help="Systematically run greedy cumulative masking for every held-out TSF true positive.",
    )
    return parser.parse_args()


def load_true_positive_cases(predictions: pd.DataFrame) -> pd.DataFrame:
    tsf = predictions.loc[predictions["model"].eq("tsf")].copy()
    required = {"source_window_row", "target_label", "prediction_sep", "score"}
    missing = required.difference(tsf.columns)
    if missing:
        raise ValueError(f"Final-test predictions are missing: {sorted(missing)}")
    true_positive = tsf.loc[(tsf.target_label == 1) & (tsf.prediction_sep == 1)].copy()
    if true_positive.empty:
        raise RuntimeError("No TSF true-positive cases are available for local explanation.")
    return true_positive


def temporal_importance(classifier: object, steps: int) -> np.ndarray:
    """Aggregate Aeon's fitted temporal-importance curves to [channel, time]."""
    if not hasattr(classifier, "temporal_importance_curves"):
        raise AttributeError(
            "This Aeon TSF model does not expose temporal_importance_curves(). "
            "Use the same Aeon version used to fit the saved bundle."
        )
    result = classifier.temporal_importance_curves(return_dict=True, normalise_time_points=True)
    items = result.items() if isinstance(result, dict) else []
    if not items:
        names, curves = classifier.temporal_importance_curves(return_dict=False, normalise_time_points=True)
        items = zip(names, curves)

    combined = np.zeros((2, steps), dtype=float)
    matched = 0
    shapes: list[str] = []
    for name, curve in items:
        values = np.asarray(curve, dtype=float)
        shapes.append(f"{name}:{values.shape}")
        # Aeon TSF v1.3 stores one curve for every (representation, channel,
        # statistic) tuple, e.g. ('', 0, 'row_mean').  Preserve its channel
        # identity instead of incorrectly sharing a curve across both signals.
        if (
            isinstance(name, tuple)
            and len(name) >= 2
            and isinstance(name[1], (int, np.integer))
            and 0 <= int(name[1]) < 2
            and values.ndim == 1
            and values.size == steps
        ):
            combined[int(name[1])] += np.nan_to_num(values)
            matched += 1
        elif values.shape == (2, steps):
            combined += np.nan_to_num(values)
            matched += 1
        elif values.shape == (steps, 2):
            combined += np.nan_to_num(values.T)
            matched += 1
    if not matched or not np.isfinite(combined).any() or combined.max() <= 0:
        details = "; ".join(shapes)
        raise RuntimeError(f"Could not map TSF importance curves to channels/time. Curves: {details}")
    return combined


def temporal_importance_components(classifier: object, steps: int) -> np.ndarray:
    """Return relative TSF split-use curves for channel × statistic × time."""
    result = classifier.temporal_importance_curves(return_dict=True, normalise_time_points=True)
    items = result.items() if isinstance(result, dict) else []
    if not items:
        names, curves = classifier.temporal_importance_curves(return_dict=False, normalise_time_points=True)
        items = zip(names, curves)

    statistic_index = {"row_mean": 0, "row_slope": 1, "row_std": 2}
    components = np.zeros((2, 3, steps), dtype=float)
    for name, curve in items:
        values = np.asarray(curve, dtype=float)
        if (
            isinstance(name, tuple)
            and len(name) >= 3
            and isinstance(name[1], (int, np.integer))
            and int(name[1]) in (0, 1)
            and name[2] in statistic_index
            and values.ndim == 1
            and values.size == steps
        ):
            components[int(name[1]), statistic_index[name[2]]] += np.nan_to_num(values)
    if not np.isfinite(components).any() or components.max() <= 0:
        raise RuntimeError("Could not extract TSF mean, slope, and variability importance curves.")
    return components


def select_intervals(importance: np.ndarray, count: int) -> list[dict[str, int | float]]:
    """Pick non-overlapping, high-importance 1–3 hour channel intervals."""
    steps = importance.shape[1]
    candidates: list[dict[str, int | float]] = []
    for channel in range(importance.shape[0]):
        for width in (12, 18, 24, 36):  # 60, 90, 120, and 180 minutes
            for start in range(0, steps - width + 1):
                candidates.append(
                    {
                        "channel": channel,
                        "start": start,
                        "stop": start + width,
                        "importance": float(importance[channel, start : start + width].mean()),
                    }
                )
    candidates.sort(key=lambda row: float(row["importance"]), reverse=True)
    chosen: list[dict[str, int | float]] = []
    for candidate in candidates:
        same_channel = [row for row in chosen if row["channel"] == candidate["channel"]]
        overlap = any(
            max(int(row["start"]), int(candidate["start"]))
            < min(int(row["stop"]), int(candidate["stop"]))
            for row in same_channel
        )
        if not overlap:
            chosen.append(candidate)
        if len(chosen) == count:
            return chosen
    return chosen


def hours_before_issue(step: int, steps: int) -> float:
    return -(steps - step) / 12


def score_interval_occlusions(
    bundle: dict, raw_case: np.ndarray, intervals: list[dict[str, int | float]]
) -> pd.DataFrame:
    """Score every one-at-a-time interval replacement in one TSF call."""
    original = float(model_scores(bundle, raw_case[None, :])[0])
    medians = np.asarray(bundle["imputer"].statistics_, dtype=np.float32)
    steps = raw_case.size // 2
    altered = np.repeat(raw_case[None, :], len(intervals), axis=0)
    for number, interval in enumerate(intervals):
        channel, start, stop = (int(interval["channel"]), int(interval["start"]), int(interval["stop"]))
        offset = channel * steps
        altered[number, offset + start : offset + stop] = medians[offset + start : offset + stop]
    probabilities = model_scores(bundle, altered)
    rows: list[dict[str, object]] = []
    for interval, probability in zip(intervals, probabilities):
        channel, start, stop = (int(interval["channel"]), int(interval["start"]), int(interval["stop"]))
        rows.append(
            {
                "interval": f"{hours_before_issue(start, steps):.1f} to {hours_before_issue(stop, steps):.1f} h",
                "channel": CHANNELS[channel],
                "start_step": start,
                "stop_step": stop,
                "duration_minutes": (stop - start) * 5,
                "importance": float(interval["importance"]),
                "probability_sep": float(probability),
                "probability_drop": original - float(probability),
            }
        )
    return pd.DataFrame(rows)


def score_channel_occlusions(bundle: dict, raw_case: np.ndarray) -> pd.DataFrame:
    """Measure local TSF reliance on each complete input channel.

    A masked channel is replaced by the corresponding position-wise median
    learned by the development-data imputer.  This is a model-sensitivity
    diagnostic, rather than a physical counterfactual.
    """
    original = float(model_scores(bundle, raw_case[None, :])[0])
    steps = raw_case.size // 2
    medians = np.asarray(bundle["imputer"].statistics_, dtype=np.float32)
    variants = np.repeat(raw_case[None, :], 3, axis=0)
    variants[0, :steps] = medians[:steps]
    variants[1, steps:] = medians[steps:]
    variants[2, :] = medians
    probabilities = model_scores(bundle, variants)
    rows = [
        {"input": "Full proton + XRS-B", "probability_sep": original, "probability_drop": 0.0},
        {
            "input": "Proton channel masked",
            "probability_sep": float(probabilities[0]),
            "probability_drop": original - float(probabilities[0]),
        },
        {
            "input": "XRS-B channel masked",
            "probability_sep": float(probabilities[1]),
            "probability_drop": original - float(probabilities[1]),
        },
        {
            "input": "Both channels masked",
            "probability_sep": float(probabilities[2]),
            "probability_drop": original - float(probabilities[2]),
        },
    ]
    return pd.DataFrame(rows)


def select_faithful_case(
    bundle: dict, raw_x: np.ndarray, true_positive: pd.DataFrame, candidates: list[dict[str, int | float]]
) -> tuple[pd.Series, pd.DataFrame, str]:
    """Choose a TP with the strongest response to a fixed global candidate grid."""
    if not candidates:
        raise ValueError("No globally important TSF intervals were available for case selection.")
    source_rows = true_positive["source_window_row"].to_numpy(dtype=int)
    original = true_positive["score"].to_numpy(dtype=float)
    cases = raw_x[source_rows]
    n_cases, n_candidates = len(cases), len(candidates)
    steps = cases.shape[1] // 2
    medians = np.asarray(bundle["imputer"].statistics_, dtype=np.float32)

    # Score every candidate mask for every held-out TP in one prediction call.
    # This avoids repeatedly launching the forest's parallel prediction workers.
    altered = np.repeat(cases, n_candidates, axis=0)
    row_indices = np.arange(n_cases) * n_candidates
    for candidate_index, interval in enumerate(candidates):
        channel, start, stop = (int(interval["channel"]), int(interval["start"]), int(interval["stop"]))
        offset = channel * steps
        altered[row_indices + candidate_index, offset + start : offset + stop] = medians[
            offset + start : offset + stop
        ]
    altered_scores = model_scores(bundle, altered).reshape(n_cases, n_candidates)
    drops = original[:, None] - altered_scores
    chosen_index = int(np.argmax(drops.max(axis=1)))
    selected = true_positive.iloc[chosen_index]
    selected_occlusion = score_interval_occlusions(bundle, cases[chosen_index], candidates)
    rule = (
        "true-positive held-out case with the largest single-interval probability drop "
        "from a pre-specified grid of globally important TSF intervals"
    )
    return selected, selected_occlusion, rule


def final_occlusion_table(
    bundle: dict, raw_case: np.ndarray, local: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Include original, individual masks, and a cumulative top-three mask."""
    original = float(model_scores(bundle, raw_case[None, :])[0])
    top = local.nlargest(min(3, len(local)), "probability_drop").reset_index(drop=True)
    rows: list[dict[str, object]] = [
        {"label": "Original input", "probability_sep": original, "probability_drop": 0.0}
    ]
    for number, row in top.iterrows():
        item = row.to_dict()
        item["label"] = f"Single mask {number + 1}: {item['channel']}"
        rows.append(item)
    if len(top) > 1:
        altered = raw_case.copy()
        medians = np.asarray(bundle["imputer"].statistics_, dtype=np.float32)
        steps = raw_case.size // 2
        for _, row in top.iterrows():
            offset = int(row["channel"] == "XRS-B flux") * steps
            altered[offset + int(row["start_step"]) : offset + int(row["stop_step"])] = medians[
                offset + int(row["start_step"]) : offset + int(row["stop_step"])
            ]
        probability = float(model_scores(bundle, altered[None, :])[0])
        rows.append(
            {
                "label": "Mask I1–I3 together",
                "probability_sep": probability,
                "probability_drop": original - probability,
            }
        )
    return pd.DataFrame(rows), top


def greedy_cumulative_occlusion(
    bundle: dict,
    raw_case: np.ndarray,
    candidates: list[dict[str, int | float]],
    maximum_intervals: int,
) -> pd.DataFrame:
    """Mask the interval with the largest additional score decrease at each step."""
    if maximum_intervals < 1:
        return pd.DataFrame()
    original = float(model_scores(bundle, raw_case[None, :])[0])
    current = raw_case.copy()
    medians = np.asarray(bundle["imputer"].statistics_, dtype=np.float32)
    steps = raw_case.size // 2
    remaining = list(candidates)
    rows: list[dict[str, object]] = [
        {
            "masked_intervals": 0,
            "label": "Original input",
            "probability_sep": original,
            "step_decrease": 0.0,
            "total_decrease": 0.0,
        }
    ]
    for step in range(1, min(maximum_intervals, len(remaining)) + 1):
        choices = score_interval_occlusions(bundle, current, remaining)
        choice_index = int(choices["probability_drop"].to_numpy().argmax())
        choice = choices.iloc[choice_index]
        additional_drop = float(choice["probability_drop"])
        if additional_drop <= 0:
            break
        interval = remaining.pop(choice_index)
        channel, start, stop = (int(interval["channel"]), int(interval["start"]), int(interval["stop"]))
        offset = channel * steps
        current[offset + start : offset + stop] = medians[offset + start : offset + stop]
        probability = float(choice["probability_sep"])
        rows.append(
            {
                "masked_intervals": step,
                "label": f"I{step}: {CHANNELS[channel]} {hours_before_issue(start, steps):.1f} to "
                f"{hours_before_issue(stop, steps):.1f} h",
                "channel": CHANNELS[channel],
                "start_step": start,
                "stop_step": stop,
                "duration_minutes": (stop - start) * 5,
                "probability_sep": probability,
                "step_decrease": additional_drop,
                "total_decrease": original - probability,
            }
        )
        if probability < 0.5:
            break
    return pd.DataFrame(rows)


def scan_all_true_positives(
    bundle: dict,
    raw_x: np.ndarray,
    true_positive: pd.DataFrame,
    candidates: list[dict[str, int | float]],
    maximum_intervals: int,
) -> tuple[pd.DataFrame, dict[int, pd.DataFrame]]:
    """Greedily mask all held-out TPs in batches, preserving one fixed candidate set."""
    if not candidates:
        raise ValueError("No candidate intervals are available for the all-case scan.")
    source_rows = true_positive["source_window_row"].to_numpy(dtype=int)
    current = raw_x[source_rows].copy()
    n_cases, n_features = current.shape
    n_candidates = len(candidates)
    steps = n_features // 2
    medians = np.asarray(bundle["imputer"].statistics_, dtype=np.float32)
    original_scores = model_scores(bundle, current)
    current_scores = original_scores.copy()
    available = np.ones((n_cases, n_candidates), dtype=bool)
    active = np.ones(n_cases, dtype=bool)
    traces: dict[int, list[dict[str, object]]] = {
        int(source_row): [
            {
                "masked_intervals": 0,
                "label": "Original input",
                "probability_sep": float(original_scores[index]),
                "step_decrease": 0.0,
                "total_decrease": 0.0,
            }
        ]
        for index, source_row in enumerate(source_rows)
    }

    for step in range(1, min(maximum_intervals, n_candidates) + 1):
        active_indices = np.flatnonzero(active)
        if not len(active_indices):
            break
        # One model call scores every possible next mask for every still-active case.
        base = current[active_indices]
        altered = np.repeat(base, n_candidates, axis=0)
        tiled_rows = np.arange(len(active_indices)) * n_candidates
        for candidate_index, interval in enumerate(candidates):
            channel, start, stop = (int(interval["channel"]), int(interval["start"]), int(interval["stop"]))
            offset = channel * steps
            altered[tiled_rows + candidate_index, offset + start : offset + stop] = medians[
                offset + start : offset + stop
            ]
        scores = model_scores(bundle, altered).reshape(len(active_indices), n_candidates)
        drops = current_scores[active_indices, None] - scores
        drops[~available[active_indices]] = -np.inf
        selected_candidates = drops.argmax(axis=1)
        selected_drops = drops[np.arange(len(active_indices)), selected_candidates]

        for local_index, case_index in enumerate(active_indices):
            additional_drop = float(selected_drops[local_index])
            if not np.isfinite(additional_drop) or additional_drop <= 0:
                active[case_index] = False
                continue
            candidate_index = int(selected_candidates[local_index])
            interval = candidates[candidate_index]
            channel, start, stop = (int(interval["channel"]), int(interval["start"]), int(interval["stop"]))
            offset = channel * steps
            probability = float(scores[local_index, candidate_index])
            current[case_index, offset + start : offset + stop] = medians[offset + start : offset + stop]
            current_scores[case_index] = probability
            available[case_index, candidate_index] = False
            traces[int(source_rows[case_index])].append(
                {
                    "masked_intervals": step,
                    "label": f"I{step}: {CHANNELS[channel]} {hours_before_issue(start, steps):.1f} to "
                    f"{hours_before_issue(stop, steps):.1f} h",
                    "channel": CHANNELS[channel],
                    "start_step": start,
                    "stop_step": stop,
                    "duration_minutes": (stop - start) * 5,
                    "probability_sep": probability,
                    "step_decrease": additional_drop,
                    "total_decrease": float(original_scores[case_index] - probability),
                }
            )
            if probability < 0.5:
                active[case_index] = False

    summary_rows: list[dict[str, object]] = []
    converted_traces: dict[int, pd.DataFrame] = {}
    for case_index, source_row in enumerate(source_rows):
        trace = pd.DataFrame(traces[int(source_row)])
        converted_traces[int(source_row)] = trace
        final = trace.iloc[-1]
        flip_rows = trace.loc[trace["probability_sep"] < 0.5]
        summary_rows.append(
            {
                "source_window_row": int(source_row),
                "original_probability_sep": float(original_scores[case_index]),
                "final_probability_sep": float(final["probability_sep"]),
                "total_decrease": float(final["total_decrease"]),
                "intervals_masked": int(final["masked_intervals"]),
                "decision_flipped": bool(not flip_rows.empty),
                "intervals_to_flip": int(flip_rows.iloc[0]["masked_intervals"]) if not flip_rows.empty else np.nan,
            }
        )
    return pd.DataFrame(summary_rows), converted_traces


def plot_global(components: np.ndarray, destination: Path) -> None:
    """Plot a readable six-row map rather than an over-aggregated two-line curve."""
    steps = components.shape[-1]
    rows = components.reshape(6, steps)
    normalised = rows / np.maximum(rows.max(axis=1, keepdims=True), 1e-12)
    labels = [
        "Proton flux — interval mean",
        "Proton flux — interval slope",
        "Proton flux — interval variability",
        "XRS-B flux — interval mean",
        "XRS-B flux — interval slope",
        "XRS-B flux — interval variability",
    ]
    fig, axis = plt.subplots(figsize=(11.2, 4.6), constrained_layout=True)
    image = axis.imshow(
        normalised,
        aspect="auto",
        interpolation="nearest",
        cmap="YlOrRd",
        extent=(-24, 0, 6, 0),
        vmin=0,
        vmax=1,
    )
    axis.axhline(3, color="white", linewidth=2.2)
    axis.set_yticks(np.arange(6) + 0.5, labels)
    axis.set_xticks([-24, -18, -12, -6, 0])
    axis.set_xlabel("Hours before forecast issue")
    axis.set_title("TSF global temporal importance by channel and interval statistic", loc="left", fontweight="bold")
    axis.tick_params(axis="y", labelsize=9)
    axis.spines[["top", "right"]].set_visible(False)
    colorbar = fig.colorbar(image, ax=axis, shrink=0.78, pad=0.015)
    colorbar.set_label("Relative split use within each row", fontsize=9)
    fig.text(
        0.50,
        -0.04,
        "This map shows where TSF repeatedly used interval mean, slope, or variability. It does not show direction or causal effect.",
        ha="center",
        fontsize=8.7,
    )
    fig.savefig(destination, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_case(raw_case: np.ndarray, case: pd.Series, intervals: pd.DataFrame, destination: Path) -> None:
    steps = raw_case.size // 2
    hours = np.linspace(-steps / 12, 0, steps)
    fig, axes = plt.subplots(2, 1, figsize=(12, 6.4), sharex=True, constrained_layout=True)
    colours = ("#d95f02", "#1b75a5", "#8e5ea2")
    for channel, axis in enumerate(axes):
        axis.plot(hours, raw_case[channel * steps : (channel + 1) * steps], color="#273c55", linewidth=1.8)
        for number, (_, interval) in enumerate(intervals.iterrows(), start=1):
            interval_channel = 0 if interval["channel"] == CHANNELS[0] else 1
            if interval_channel != channel:
                continue
            # Local occlusion results store the interval bounds as
            # ``start_step``/``stop_step``; candidate intervals use
            # ``start``/``stop``.  Accept either representation so the
            # displayed overlay is exactly the one evaluated by occlusion.
            start_key = "start_step" if "start_step" in interval.index else "start"
            stop_key = "stop_step" if "stop_step" in interval.index else "stop"
            start, stop = int(interval[start_key]), int(interval[stop_key])
            colour = colours[number - 1]
            axis.axvspan(hours[start], hours[stop - 1], color=colour, alpha=0.20)
            axis.text(
                (hours[start] + hours[stop - 1]) / 2,
                axis.get_ylim()[1],
                f"I{number}",
                ha="center",
                va="top",
                fontsize=10,
                fontweight="bold",
                color=colour,
            )
        axis.set_ylabel(f"{CHANNELS[channel]}\n(log10)")
        axis.grid(alpha=0.25)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_title(
        f"Held-out SEP case | actual SEP; TSF predicted SEP; P(SEP)={float(case['score']):.2f}",
        loc="left",
        fontweight="bold",
    )
    axes[1].set_xlabel("Hours before forecast issue")
    fig.text(
        0.5,
        -0.02,
        "I1–I3 are the same intervals evaluated one at a time in the individual-occlusion chart.",
        ha="center",
        fontsize=9,
    )
    fig.savefig(destination, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_occlusion(occlusion: pd.DataFrame, destination: Path) -> None:
    """Show original plus the three matching one-at-a-time masks only."""
    table = occlusion.head(4).copy()
    colours = ["#AAB7C4", "#d95f02", "#1b75a5", "#8e5ea2"]
    positions = np.arange(len(table))[::-1]
    fig, axis = plt.subplots(figsize=(8.4, 4.4), constrained_layout=True)
    axis.barh(positions, table.probability_sep, color=colours)
    axis.axvline(0.5, color="#b44242", linestyle="--", linewidth=1.5, label="decision threshold")
    labels = ["Original input"]
    for number, (_, row) in enumerate(table.iloc[1:].iterrows(), start=1):
        labels.append(f"I{number}: {row['channel']}\n{row['interval']}")
    axis.set_yticks(positions, labels)
    axis.set_xlim(0, 1.03)
    axis.set_xlabel("TSF SEP probability")
    axis.set_title("Individual TSF occlusion effects", loc="left", fontweight="bold")
    for y, probability, drop in zip(positions, table.probability_sep, table.probability_drop):
        label = f"{probability:.2f}" if drop == 0 else f"{probability:.2f}  (drop {drop:.2f})"
        axis.text(probability + 0.015, y, label, va="center", fontweight="bold")
    axis.grid(axis="x", alpha=0.25)
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.legend(frameon=False, loc="lower right")
    fig.text(
        0.5,
        -0.02,
        "Each interval is replaced independently; individual probability drops should not be added together.",
        ha="center",
        fontsize=9,
    )
    fig.savefig(destination, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_cumulative_occlusion(table: pd.DataFrame, destination: Path) -> None:
    if table.empty:
        return
    fig, axis = plt.subplots(figsize=(8.4, 4.5), constrained_layout=True)
    axis.plot(
        table["masked_intervals"],
        table["probability_sep"],
        marker="o",
        color="#d95f02",
        linewidth=2.5,
        markersize=6,
    )
    axis.axhline(0.5, color="#b44242", linestyle="--", linewidth=1.5, label="decision threshold")
    final = table.iloc[-1]
    if float(final["probability_sep"]) < 0.5:
        message = f"Decision changes after {int(final['masked_intervals'])} intervals"
    else:
        message = f"SEP retained after {int(final['masked_intervals'])} intervals"
    axis.annotate(
        message,
        xy=(float(final["masked_intervals"]), float(final["probability_sep"])),
        xytext=(0.52, 0.18),
        textcoords="axes fraction",
        arrowprops={"arrowstyle": "->", "color": "#4b5563"},
        fontsize=10,
    )
    axis.set_ylim(0, 1.04)
    axis.set_xlim(0, max(1, int(table["masked_intervals"].max())) + 0.5)
    axis.set_xlabel("Selected 60-minute regions masked sequentially")
    axis.set_ylabel("TSF SEP probability")
    axis.set_title("Cumulative TSF occlusion sensitivity", loc="left", fontweight="bold")
    axis.grid(alpha=0.25)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False, loc="upper right")
    fig.savefig(destination, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_channel_occlusion(table: pd.DataFrame, destination: Path) -> None:
    """Plot complete-channel sensitivity for one held-out case."""
    colours = ["#AAB7C4", "#d95f02", "#1b75a5", "#7B5AA6"]
    positions = np.arange(len(table))[::-1]
    fig, axis = plt.subplots(figsize=(8.4, 4.3), constrained_layout=True)
    axis.barh(positions, table["probability_sep"], color=colours)
    axis.axvline(0.5, color="#b44242", linestyle="--", linewidth=1.5, label="decision threshold")
    axis.set_yticks(positions, table["input"])
    axis.set_xlim(0, 1.03)
    axis.set_xlabel("TSF SEP probability")
    axis.set_title("Whole-channel occlusion sensitivity", loc="left", fontweight="bold")
    for y, probability, drop in zip(positions, table["probability_sep"], table["probability_drop"]):
        label = f"{probability:.2f}" if drop == 0 else f"{probability:.2f}  (drop {drop:.2f})"
        axis.text(probability + 0.015, y, label, va="center", fontweight="bold")
    axis.grid(axis="x", alpha=0.25)
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.legend(frameon=False, loc="lower right")
    fig.text(
        0.5,
        -0.02,
        "Masked channels are replaced with development-data reference values; this tests model sensitivity, not physical causality.",
        ha="center",
        fontsize=9,
    )
    fig.savefig(destination, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main(args: argparse.Namespace | None = None) -> None:
    if args is None:
        args = arguments()
    args.data_root = args.data_root.expanduser().resolve()
    args.run_dir = args.run_dir.expanduser().resolve()
    output = args.output_dir.expanduser().resolve() if args.output_dir else args.run_dir / "tsf_explanations"
    output.mkdir(parents=True, exist_ok=True)

    bundle_path = args.run_dir / "saved_models" / "tsf_final.joblib"
    predictions_path = args.run_dir / "final_test_predictions.csv"
    if not bundle_path.is_file() or not predictions_path.is_file():
        raise FileNotFoundError("Expected saved_models/tsf_final.joblib and final_test_predictions.csv in --run-dir.")
    bundle = joblib.load(bundle_path)
    if bundle.get("name") != "tsf":
        raise ValueError("The supplied TSF model bundle does not identify itself as 'tsf'.")

    windows = read_windows(args.data_root)
    raw_full, _ = make_raw_features(args.data_root, windows)
    raw_x = select_history(raw_full, args.history_hours * 12)
    true_positive = load_true_positive_cases(pd.read_csv(predictions_path))
    importance = temporal_importance(bundle["classifier"], raw_x.shape[1] // 2)
    importance_components = temporal_importance_components(bundle["classifier"], raw_x.shape[1] // 2)
    candidates = select_intervals(
        importance,
        max(30, args.top_intervals * 10, args.max_cumulative_intervals),
    )
    scan_summary: pd.DataFrame | None = None
    if args.scan_all_true_positives:
        if args.case_row is not None:
            raise ValueError("Use either --case-row or --scan-all-true-positives, not both.")
        scan_summary, scan_traces = scan_all_true_positives(
            bundle,
            raw_x,
            true_positive,
            candidates,
            args.max_cumulative_intervals,
        )
        flipped = scan_summary.loc[scan_summary["decision_flipped"]].copy()
        if not flipped.empty:
            chosen = flipped.sort_values(
                ["intervals_to_flip", "final_probability_sep", "total_decrease"],
                ascending=[True, True, False],
            ).iloc[0]
            selection_rule = (
                "held-out true-positive selected from a systematic all-case greedy-occlusion scan: "
                f"decision flipped after {int(chosen['intervals_to_flip'])} intervals "
                f"({len(flipped)}/{len(scan_summary)} true positives flipped)"
            )
        else:
            chosen = scan_summary.sort_values("total_decrease", ascending=False).iloc[0]
            selection_rule = (
                "held-out true-positive selected from a systematic all-case greedy-occlusion scan: "
                f"largest probability decrease; 0/{len(scan_summary)} true positives flipped"
            )
        row = int(chosen["source_window_row"])
        case = true_positive.loc[true_positive.source_window_row.eq(row)].iloc[0]
        local = score_interval_occlusions(bundle, raw_x[row], candidates)
        cumulative = scan_traces[row]
        scan_summary.to_csv(output / "tsf_all_true_positive_cumulative_scan.csv", index=False)
    elif args.case_row is not None:
        matches = true_positive.loc[true_positive.source_window_row.eq(args.case_row)]
        if len(matches) != 1:
            raise ValueError("--case-row must identify exactly one TSF true-positive held-out case.")
        case = matches.iloc[0]
        selection_rule = "user-selected true-positive held-out case"
        local = score_interval_occlusions(bundle, raw_x[int(case.source_window_row)], candidates)
    else:
        case, local, selection_rule = select_faithful_case(bundle, raw_x, true_positive, candidates)
    row = int(case.source_window_row)
    model_score = float(model_scores(bundle, raw_x[row : row + 1])[0])
    if not np.isclose(model_score, float(case["score"]), atol=1e-6):
        raise RuntimeError("Saved TSF score does not match stored random-test prediction; refusing to explain a mismatched model.")

    occlusion, top = final_occlusion_table(bundle, raw_x[row], local)
    channel_occlusion = score_channel_occlusions(bundle, raw_x[row])
    if scan_summary is None:
        cumulative = greedy_cumulative_occlusion(
            bundle,
            raw_x[row],
            candidates,
            args.max_cumulative_intervals,
        )
    # Keep I1-I3 consistent between the shaded local input and the individual
    # occlusion chart.  The cumulative curve remains a separate sequential test.
    shown = top.head(args.top_intervals).reset_index(drop=True)

    plot_global(importance_components, output / "01_tsf_global_temporal_importance.png")
    plot_case(raw_x[row], case, shown, output / "02_tsf_random_heldout_sep_case.png")
    plot_occlusion(occlusion, output / "03_tsf_occlusion_faithfulness.png")
    plot_cumulative_occlusion(cumulative, output / "04_tsf_cumulative_occlusion.png")
    plot_channel_occlusion(channel_occlusion, output / "05_tsf_channel_occlusion.png")
    occlusion.to_csv(output / "tsf_case_occlusion.csv", index=False)
    cumulative.to_csv(output / "tsf_cumulative_occlusion.csv", index=False)
    channel_occlusion.to_csv(output / "tsf_channel_occlusion.csv", index=False)
    pd.DataFrame(
        {
            "source_window_row": [row],
            "window_begin": [case.get("window_begin")],
            "window_end": [case.get("window_end")],
            "actual_sep": [int(case["target_label"])],
            "predicted_sep": [int(case["prediction_sep"])],
            "probability_sep": [float(case["score"])],
            "selection_rule": [selection_rule],
            "largest_single_interval_probability_drop": [float(top["probability_drop"].max())],
        }
    ).to_csv(output / "selected_random_heldout_case.csv", index=False)
    print(f"Wrote TSF explanation figures to {output}")
    print(occlusion.round(4).to_string(index=False))
    print("\nGreedy cumulative masking:")
    print(cumulative.round(4).to_string(index=False))
    print("\nWhole-channel occlusion:")
    print(channel_occlusion.round(4).to_string(index=False))
    if scan_summary is not None:
        print(
            "\nAll-case scan: "
            f"{int(scan_summary['decision_flipped'].sum())}/{len(scan_summary)} held-out TSF true positives flipped."
        )


if __name__ == "__main__":
    main()
