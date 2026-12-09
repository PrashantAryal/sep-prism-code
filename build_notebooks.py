"""Create the six clean, staged project notebooks.

The notebooks call the reusable runners directly; they do not replay old CSV
results.  Re-run this file whenever notebook templates need refreshing.
"""

from __future__ import annotations

import json
from pathlib import Path
from textwrap import dedent


ROOT = Path(__file__).resolve().parent
NOTEBOOKS = ROOT / "notebooks"


def cell(source: str, kind: str = "code") -> dict:
    return {
        "cell_type": kind,
        "metadata": {},
        "source": [line + "\n" for line in dedent(source).strip().splitlines()],
        **({"execution_count": None, "outputs": []} if kind == "code" else {}),
    }


def write(name: str, cells: list[dict]) -> None:
    notebook = {
        "cells": cells,
        "metadata": {"kernelspec": {"display_name": "Python (prashant_ts)", "language": "python", "name": "prashant_ts"}, "language_info": {"name": "python"}},
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    (NOTEBOOKS / name).write_text(json.dumps(notebook, indent=2), encoding="utf-8")


SETUP = """
from pathlib import Path
from argparse import Namespace
import os, sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

PROJECT_ROOT = Path.cwd().resolve()
if PROJECT_ROOT.name == "notebooks":
    PROJECT_ROOT = PROJECT_ROOT.parent
if not (PROJECT_ROOT / "src" / "runners").is_dir():
    raise RuntimeError("Start Jupyter in sep-prism-prediction or sep-prism-prediction/notebooks.")
sys.path[:0] = [str(PROJECT_ROOT / "src"), str(PROJECT_ROOT / "src" / "runners")]

DATA_ROOT = Path(os.environ.get("SEP_DATA_ROOT", "/home/dmlab/Prashant/sep_prism_data"))
RESULTS = PROJECT_ROOT / "results"
SPLIT_DIR = RESULTS / "splits" / "final_holdout_20pct"
MANIFEST = SPLIT_DIR / "split_manifest.csv"
RESULTS.mkdir(exist_ok=True)
"""


write("01_analysis_visualization.ipynb", [
    cell("# 01 — Analysis and data split", "markdown"),
    cell(SETUP),
    cell("""
from run_experiments import make_raw_features, read_windows
from create_final_holdout_split import main as create_split

windows = read_windows(DATA_ROOT)
print(windows["Future_OSEP_label"].value_counts().rename({0: "NSEP", 1: "SEP"}))
print(f"Windows: {len(windows):,}")

if not MANIFEST.exists():
    create_split(Namespace(data_root=DATA_ROOT, output_dir=SPLIT_DIR,
                           label_column="Future_OSEP_label", test_fraction=0.20, seed=42))
else:
    print(f"Reusing locked manifest: {MANIFEST}")
manifest = pd.read_csv(MANIFEST)
display(manifest.groupby(["dataset_role", "Future_OSEP_label"]).size().rename("count").reset_index())
"""),
    cell("""
raw_x, _ = make_raw_features(DATA_ROOT, windows)
chosen = []
for label, title in [(1, "SEP"), (0, "NSEP")]:
    row = int(np.flatnonzero(windows["Future_OSEP_label"].to_numpy() == label)[0])
    chosen.append(row)
    fig, axes = plt.subplots(2, 1, figsize=(10, 4.5), sharex=True)
    axes[0].plot(raw_x[row, :288], color="#c23b22", lw=1.4, label="log10 proton flux")
    axes[1].plot(raw_x[row, 288:], color="#176d8a", lw=1.4, label="log10 XRS-B")
    for ax in axes:
        ax.legend(frameon=False, loc="best"); ax.set_ylabel("log10 value")
    axes[1].set_xlabel("5-minute step in previous 24 h")
    fig.suptitle(f"Example {title} input window")
    fig.tight_layout()
    plt.show()
"""),
])

write("02_window_finalization.ipynb", [
    cell("# 02 — Window finalization", "markdown"), cell(SETUP),
    cell("""
from run_final_holdout_models import main as run_models

RUN_EXPERIMENTS = False  # Set True once; each history uses development rows only.
HISTORIES = (6, 12, 24)
for hours in HISTORIES:
    run_name = f"window_selection/shapelets_{hours}h"
    if RUN_EXPERIMENTS:
        run_models(Namespace(data_root=DATA_ROOT, split_dir=SPLIT_DIR, results_dir=RESULTS,
            run_name=run_name, label_column="Future_OSEP_label", history_hours=hours,
            models=["random_shapelets"], development_folds=5, negative_per_positive=5,
            rf_trees=200, tsf_trees=150, shapelets=300, lengths=[9,18,36],
            minirocket_kernels=800, max_dilations_per_kernel=32, n_jobs=-1, seed=42,
            skip_final_test=True))
"""),
    cell("""
rows = []
for hours in HISTORIES:
    path = RESULTS / f"window_selection/shapelets_{hours}h/development_cv_summary.csv"
    if path.exists():
        table = pd.read_csv(path, header=[0, 1], index_col=0)
        row = {"history_hours": hours}
        for metric in ["tss","hss","average_precision","roc_auc","precision","recall","f1"]:
            row[metric] = table.loc["random_shapelets", (metric, "mean")]
            row[f"{metric}_std"] = table.loc["random_shapelets", (metric, "std")]
        rows.append(row)
if not rows:
    print("No development-CV summaries found. Set RUN_EXPERIMENT = True in the previous cell and run it first.")
else:
    window_comparison = pd.DataFrame(rows).sort_values("history_hours")
    display(window_comparison.round(4))
"""),
])

write("03_normalization_finalization.ipynb", [
    cell("# 03 — Normalization finalization", "markdown"), cell(SETUP),
    cell("""
from run_random_shapelet_normalization_nested_cv import main as run_normalization

SELECTED_HISTORY_HOURS = 24  # Edit after Notebook 02.
RUN_EXPERIMENT = False
RUN_NAME = f"normalization_selection/{SELECTED_HISTORY_HOURS}h"
if RUN_EXPERIMENT:
    run_normalization(Namespace(data_root=DATA_ROOT, results_dir=RESULTS, run_name=RUN_NAME,
        label_column="Future_OSEP_label", split_manifest=MANIFEST,
        history_hours=SELECTED_HISTORY_HOURS, normalizations=["log10","per_window_zscore","per_window_minmax"],
        shapelets=300, lengths=[9,18,36], negative_per_positive=5,
        folds=5, inner_folds=3, n_jobs=-1, seed=42))
"""),
    cell("""
inner = RESULTS / RUN_NAME / "inner_normalization_metrics.csv"
if inner.exists():
    scores = pd.read_csv(inner).groupby("normalization")[["tss","hss","average_precision","roc_auc","precision","recall","f1"]].agg(["mean","std"])
    display(scores.round(4))
else:
    print("Run the preceding cell first.")
"""),
])

write("04_imbalance_handling.ipynb", [
    cell("# 04 — Imbalance handling", "markdown"), cell(SETUP),
    cell("""
from run_random_shapelet_imbalance_nested_cv import main as run_imbalance

SELECTED_HISTORY_HOURS = 24  # Edit after Notebook 02.
SELECTED_NORMALIZATION = "log10"  # Edit after Notebook 03.
STRATEGIES = ["none", "class_weight_balanced", "undersample_1to10", "undersample_1to5", "undersample_1to1", "gaussian_oversample_1to5"]
RUN_EXPERIMENT = False
RUN_NAME = f"imbalance_selection/{SELECTED_HISTORY_HOURS}h_{SELECTED_NORMALIZATION}"
if SELECTED_NORMALIZATION != "log10":
    raise ValueError("The current imbalance runner is for the log10 representation. Use log10 or extend the runner first.")
if RUN_EXPERIMENT:
    run_imbalance(Namespace(data_root=DATA_ROOT, results_dir=RESULTS, run_name=RUN_NAME,
        label_column="Future_OSEP_label", split_manifest=MANIFEST,
        history_hours=SELECTED_HISTORY_HOURS, shapelets=300, lengths=[9,18,36],
        folds=5, inner_folds=3, gaussian_sigma=0.05, strategies=STRATEGIES,
        n_jobs=-1, seed=42))
"""),
    cell("""
inner = RESULTS / RUN_NAME / "inner_imbalance_metrics.csv"
if inner.exists():
    comparison = pd.read_csv(inner).groupby("strategy")[["tss","hss","average_precision","roc_auc","precision","recall","f1"]].agg(["mean","std"])
    display(comparison.round(4))
else:
    print("Run the preceding cell first.")
"""),
])

write("05_model_training_evaluation.ipynb", [
    cell("# 05 — Model training and evaluation", "markdown"), cell(SETUP),
    cell("""
from run_final_holdout_models import main as run_models

# Freeze these only after Notebooks 02–04 are reviewed.
HISTORY_HOURS = 24
NORMALIZATION = "log10"
NEGATIVE_PER_POSITIVE = 5
RUN_FINAL_TEST = False  # Leave False during model selection. Set True once only.
RUN_NAME = f"frozen_models/{HISTORY_HOURS}h_{NORMALIZATION}_1to{NEGATIVE_PER_POSITIVE}"

run_models(Namespace(data_root=DATA_ROOT, split_dir=SPLIT_DIR, results_dir=RESULTS,
    run_name=RUN_NAME, label_column="Future_OSEP_label", history_hours=HISTORY_HOURS,
    models=["random_forest","logistic_regression","tsf","random_shapelets","minirocket"],
    development_folds=5, negative_per_positive=NEGATIVE_PER_POSITIVE,
    rf_trees=200, tsf_trees=150, shapelets=300, lengths=[9,18,36],
    minirocket_kernels=800, max_dilations_per_kernel=32, n_jobs=-1, seed=42,
    skip_final_test=not RUN_FINAL_TEST))
"""),
    cell("""
run_dir = RESULTS / RUN_NAME
summary = pd.read_csv(run_dir / "development_cv_summary.csv", header=[0,1], index_col=0)
display(summary.round(4))
final_path = run_dir / "final_test_metrics.csv"
if final_path.exists():
    display(pd.read_csv(final_path).set_index("model").round(4))
    print("Saved bundles:", sorted(p.name for p in (run_dir / "saved_models").glob("*.joblib")))
else:
    print("Development CV completed. The locked final test has not been accessed.")
"""),
    cell("""
# ROC curves and confusion matrices appear only after the intentional final run.
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay
predictions = run_dir / "final_test_predictions.csv"
if predictions.exists():
    data = pd.read_csv(predictions)
    fig, axes = plt.subplots(1, 2, figsize=(10,4))
    for model, group in data.groupby("model"):
        RocCurveDisplay.from_predictions(group.target_label, group.score, name=model, ax=axes[0])
    axes[0].set_title("Final-test ROC curves")
    best = data.model.iloc[0]
    group = data[data.model == best]
    ConfusionMatrixDisplay.from_predictions(group.target_label, group.prediction_sep, ax=axes[1], colorbar=False)
    axes[1].set_title(f"Final-test confusion matrix: {best}")
    fig.tight_layout()
else:
    print("Run final evaluation first.")
"""),
])

write("06_interpretability_explainability.ipynb", [
    cell("# 06 — Random Shapelets + Ridge explanations", "markdown"), cell(SETUP),
    cell("""
import joblib

HISTORY_HOURS = 24
NEGATIVE_PER_POSITIVE = 5
RUN_NAME = f"frozen_models/{HISTORY_HOURS}h_log10_1to{NEGATIVE_PER_POSITIVE}"
RUN_DIR = RESULTS / RUN_NAME
BUNDLE_PATH = RUN_DIR / "saved_models" / "random_shapelets_final.joblib"
if not BUNDLE_PATH.exists():
    raise FileNotFoundError("Run Notebook 05 once with RUN_FINAL_TEST=True to create the saved model.")
bundle = joblib.load(BUNDLE_PATH)
provenance = bundle["shapelet_provenance"].copy()
coef = bundle["classifier"].coef_.ravel()
provenance["distance_coefficient"] = coef[0::2]
provenance["location_coefficient"] = coef[1::2]
provenance["support"] = np.where(provenance.distance_coefficient < 0, "SEP", "NSEP")
display(provenance.sort_values("distance_coefficient").head(10))
"""),
    cell("""
# Change TOP_PER_CLASS or the title/colours below and rerun this cell only.
TOP_PER_CLASS = 5
fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
for ax, support, ascending, colour in zip(axes, ["SEP", "NSEP"], [True, False], ["#bf3f2f", "#237b70"]):
    view = provenance[provenance.support == support].sort_values("distance_coefficient", ascending=ascending).head(TOP_PER_CLASS)
    ax.barh(range(len(view)), view.distance_coefficient, color=colour)
    ax.set_yticks(range(len(view)), [f"P{int(i)} | {c} | {m} min" for i,c,m in zip(view["rank"],view["channel"],view["length_minutes"])])
    ax.axvline(0, color="black", lw=.8); ax.set_title(f"{support}-supporting shapelets")
    ax.set_xlabel("Ridge distance coefficient")
fig.tight_layout()
out = RUN_DIR / "explanations"; out.mkdir(exist_ok=True)
fig.savefig(out / "global_shapelet_coefficients.png", dpi=220, bbox_inches="tight")
plt.show()
"""),
    cell("""
# Saved model contents are reusable: changing figures never retrains the model.
print("Bundle:", BUNDLE_PATH)
print("Shapelets:", len(bundle["shapelets"]))
print("Available objects:", sorted(bundle))
print("Figure:", RUN_DIR / "explanations" / "global_shapelet_coefficients.png")
"""),
])

# Replace the simple template above with the final-model explanation notebook.
# It only loads a saved bundle and its held-out predictions; it never refits it.
write("06_interpretability_explainability.ipynb", [
    cell("# 06 - Random Shapelets + Ridge explanations", "markdown"), cell(SETUP),
    cell("""
import json
import joblib
from run_experiments import make_raw_features, read_windows
from run_final_holdout_models import as_channels, model_scores, select_history
from run_random_shapelet_cv import transform_all_cases

HISTORY_HOURS = 6
NEGATIVE_PER_POSITIVE = 5
RUN_NAME = f"final_{HISTORY_HOURS}h_log10_1to{NEGATIVE_PER_POSITIVE}"
RUN_DIR = RESULTS / RUN_NAME
BUNDLE_PATH = RUN_DIR / "saved_models" / "random_shapelets_final.joblib"
PREDICTIONS_PATH = RUN_DIR / "final_test_predictions.csv"
if not BUNDLE_PATH.exists():
    raise FileNotFoundError(f"Missing saved model: {BUNDLE_PATH}")
if not PREDICTIONS_PATH.exists():
    raise FileNotFoundError(f"Missing final-test predictions: {PREDICTIONS_PATH}")

bundle = joblib.load(BUNDLE_PATH)
provenance = bundle["shapelet_provenance"].copy()
coef = bundle["classifier"].coef_.ravel()
provenance["distance_coefficient"] = coef[0::2]
provenance["location_coefficient"] = coef[1::2]
provenance["support"] = np.where(provenance.distance_coefficient < 0, "SEP", "NSEP")
EXPLANATIONS = RUN_DIR / "explanations"
EXPLANATIONS.mkdir(exist_ok=True)
print(f"Loaded saved model: {BUNDLE_PATH.name}")
print(f"Shapelets: {len(bundle['shapelets'])}; this notebook does not retrain the model.")
"""),
    cell("""
# Global gallery: every plotted pattern is a real segment mined from final-training data.
TOP_PER_CLASS = 3
sep_patterns = provenance.query("support == 'SEP'").nsmallest(TOP_PER_CLASS, "distance_coefficient")
nsep_patterns = provenance.query("support == 'NSEP'").nlargest(TOP_PER_CLASS, "distance_coefficient")
gallery = pd.concat([sep_patterns, nsep_patterns], ignore_index=True)

fig, axes = plt.subplots(2, TOP_PER_CLASS, figsize=(13, 6), squeeze=False)
for axis, (_, pattern) in zip(axes.flat, gallery.iterrows()):
    values = np.asarray(json.loads(pattern.shapelet_values), dtype=float)
    colour = "#bd3b2c" if pattern.support == "SEP" else "#237b70"
    axis.plot(np.arange(len(values)) * 5, values, color=colour, lw=2)
    axis.set_title(f"P{int(pattern['rank'])}  {pattern['support']}\\n{pattern['channel']} | {int(pattern['length_minutes'])} min", fontsize=10)
    axis.set_xlabel("minutes within shapelet")
    axis.set_ylabel("log10 value")
    axis.spines[["top", "right"]].set_visible(False)
fig.suptitle("Global gallery: real training-mined shapelets", fontsize=15, y=1.02)
fig.tight_layout()
fig.savefig(EXPLANATIONS / "01_global_shapelet_gallery.png", dpi=220, bbox_inches="tight")
plt.show()
"""),
    cell("""
# Choose one real held-out true-positive window. Change CASE_RANK to inspect another case.
CASE_RANK = 0
TOP_CASE_PATTERNS = 3
predictions = pd.read_csv(PREDICTIONS_PATH)
tp = predictions.query("model == 'random_shapelets' and target_label == 1 and prediction_sep == 1")
if tp.empty:
    raise RuntimeError("No true-positive Shapelets + Ridge final-test window is available.")
case = tp.sort_values("score", ascending=False).iloc[CASE_RANK]
source_row = int(case.source_window_row)

windows = read_windows(DATA_ROOT)
raw_full, _ = make_raw_features(DATA_ROOT, windows)
raw_case = select_history(raw_full[[source_row]], HISTORY_HOURS * 12)
filled_case = bundle["imputer"].transform(raw_case).astype(np.float32)
case_channels = as_channels(filled_case)
raw_features = transform_all_cases(case_channels, bundle["shapelets"])
scaled_features = bundle["scaler"].transform(raw_features)
decision_score = float(bundle["classifier"].decision_function(scaled_features)[0])

contributions = provenance[["rank", "channel", "length_steps", "length_minutes", "normalisation"]].copy()
contributions["distance"] = raw_features[0, 0::2]
contributions["match_position_fraction"] = raw_features[0, 1::2]
contributions["distance_contribution"] = scaled_features[0, 0::2] * coef[0::2]
contributions["location_contribution"] = scaled_features[0, 1::2] * coef[1::2]
contributions["total_contribution"] = contributions.distance_contribution + contributions.location_contribution
selected = contributions.nlargest(TOP_CASE_PATTERNS, "total_contribution").copy()
selected["display_name"] = [f"P{int(rank)}" for rank in selected["rank"]]
display(selected[["display_name", "channel", "length_minutes", "distance", "total_contribution"]].round(4))
print(f"Held-out TP source row: {source_row}; decision score: {decision_score:.3f}")
"""),
    cell("""
# Held-out input window with the three most influential matched intervals.
n_steps = case_channels.shape[-1]
hours = np.linspace(-HISTORY_HOURS, 0, n_steps, endpoint=False)
fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
names = ["log10 proton flux", "log10 XRS-B"]
colours = ["#bd3b2c", "#176d8a"]
for channel, axis in enumerate(axes):
    axis.plot(hours, case_channels[0, channel], color=colours[channel], lw=1.5, label=names[channel])
    axis.set_ylabel("log10 value")
    axis.legend(frameon=False, loc="upper left")
    axis.spines[["top", "right"]].set_visible(False)

highlight_colours = ["#f6c85f", "#9dd9d2", "#c3a6ff"]
for colour, (_, pattern) in zip(highlight_colours, selected.iterrows()):
    channel = 0 if pattern.channel == "log_proton_flux" else 1
    length = int(pattern.length_steps)
    start = int(round(float(pattern.match_position_fraction) * max(n_steps - length, 1)))
    start = int(np.clip(start, 0, n_steps - length))
    end = start + length
    axes[channel].axvspan(hours[start], hours[min(end - 1, n_steps - 1)], color=colour, alpha=.42,
                            label=f"{pattern.display_name}: {int(pattern.length_minutes)} min")
    axes[channel].legend(frameon=False, loc="upper left")

axes[-1].set_xlabel("hours before forecast origin")
fig.suptitle(f"Held-out SEP case: score = {decision_score:.2f}", fontsize=15)
fig.tight_layout()
fig.savefig(EXPLANATIONS / "02_heldout_sep_case_matches.png", dpi=220, bbox_inches="tight")
plt.show()
"""),
    cell("""
# Occlusion sensitivity replaces one matched interval with the median of its channel.
# It is a faithfulness diagnostic, not a physically causal counterfactual.
occlusion_rows = []
for _, pattern in selected.iterrows():
    channel = 0 if pattern.channel == "log_proton_flux" else 1
    length = int(pattern.length_steps)
    start = int(round(float(pattern.match_position_fraction) * max(n_steps - length, 1)))
    start = int(np.clip(start, 0, n_steps - length))
    flat_start = channel * n_steps + start
    occluded = filled_case.copy()
    channel_values = occluded[0, channel * n_steps:(channel + 1) * n_steps]
    occluded[0, flat_start:flat_start + length] = np.median(channel_values)
    score_after = float(model_scores(bundle, occluded)[0])
    occlusion_rows.append({
        "pattern": pattern.display_name,
        "channel": pattern.channel,
        "start_step": start,
        "length_minutes": int(pattern.length_minutes),
        "score_before": decision_score,
        "score_after_median_occlusion": score_after,
        "score_change": score_after - decision_score,
        "prediction_after": "SEP" if score_after >= 0 else "NSEP",
    })
occlusion = pd.DataFrame(occlusion_rows)
contributions.to_csv(EXPLANATIONS / "heldout_tp_shapelet_contributions.csv", index=False)
occlusion.to_csv(EXPLANATIONS / "heldout_tp_occlusion_sensitivity.csv", index=False)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
bars = selected.sort_values("total_contribution")
axes[0].barh(bars.display_name, bars.total_contribution, color="#bd3b2c")
axes[0].axvline(0, color="black", lw=.8)
axes[0].set_xlabel("contribution to SEP decision score")
axes[0].set_title("Why this case is classified SEP")

score_view = pd.concat([
    pd.DataFrame({"pattern": ["Original"], "score": [decision_score]}),
    occlusion.rename(columns={"score_after_median_occlusion": "score"})[["pattern", "score"]],
], ignore_index=True)
axes[1].bar(score_view.pattern, score_view.score, color=["#bd3b2c"] + ["#7f8c8d"] * len(occlusion))
axes[1].axhline(0, color="black", lw=.8)
axes[1].set_ylabel("Ridge decision score")
axes[1].set_title("Occlusion sensitivity")
axes[1].tick_params(axis="x", rotation=25)
fig.tight_layout()
fig.savefig(EXPLANATIONS / "03_local_evidence_and_occlusion.png", dpi=220, bbox_inches="tight")
plt.show()
display(occlusion.round(4))
print(f"Saved figures and tables to: {EXPLANATIONS}")
"""),
    cell("""
# Cumulative feature ablation: remove distinct supporting shapelet feature pairs
# from the linear Ridge score. A neutralised feature is set to its training mean
# (zero after StandardScaler), so this is an exact model-faithfulness diagnostic.
MAX_NEUTRALISED = 30
supporting = contributions[contributions["total_contribution"] > 0].nlargest(
    MAX_NEUTRALISED, "total_contribution"
).copy()

neutralised = scaled_features.copy()
ablation_rows = [{
    "step": 0,
    "neutralised_pattern": "None",
    "decision_score": decision_score,
    "prediction": "SEP" if decision_score >= 0 else "NSEP",
}]
for step, (_, pattern) in enumerate(supporting.iterrows(), start=1):
    feature_start = 2 * (int(pattern["rank"]) - 1)
    neutralised[0, feature_start:feature_start + 2] = 0.0
    score = float(bundle["classifier"].decision_function(neutralised)[0])
    ablation_rows.append({
        "step": step,
        "neutralised_pattern": f"P{int(pattern['rank'])}",
        "decision_score": score,
        "prediction": "SEP" if score >= 0 else "NSEP",
    })

cumulative_ablation = pd.DataFrame(ablation_rows)
cumulative_ablation.to_csv(EXPLANATIONS / "heldout_tp_cumulative_feature_ablation.csv", index=False)
flip = cumulative_ablation[cumulative_ablation["decision_score"] < 0]

fig, axis = plt.subplots(figsize=(9, 4.6))
axis.plot(cumulative_ablation.step, cumulative_ablation.decision_score, "o-", color="#c63d32", lw=2, ms=4)
axis.axhline(0, color="#34495e", lw=1)
axis.set_xlabel("supporting shapelet feature pairs neutralised")
axis.set_ylabel("Ridge decision score")
axis.set_title("Faithfulness check: cumulative shapelet-feature ablation")
axis.spines[["top", "right"]].set_visible(False)
if not flip.empty:
    first = flip.iloc[0]
    axis.scatter(first.step, first.decision_score, s=55, color="#2471a3", zorder=3)
    axis.annotate("decision flips to NSEP", xy=(first.step, first.decision_score),
                  xytext=(max(0, first.step - 8), max(cumulative_ablation.decision_score) * .65),
                  arrowprops={"arrowstyle": "->", "color": "#34495e"})
else:
    axis.text(.98, .05, "No decision flip within selected features", transform=axis.transAxes,
              ha="right", va="bottom")
fig.tight_layout()
fig.savefig(EXPLANATIONS / "04_cumulative_feature_ablation.png", dpi=220, bbox_inches="tight")
plt.show()
display(cumulative_ablation.round(4))
"""),
])

print(f"Wrote six notebooks to {NOTEBOOKS}")
