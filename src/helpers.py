"""Small shared helpers used by the staged notebooks.

Experiment-specific model implementations live in ``src/runners``.  This
module intentionally keeps only paths, fixed metric names, and safety checks.
"""

from __future__ import annotations

from pathlib import Path


METRICS = ["tss", "hss", "average_precision", "roc_auc", "precision", "recall", "f1"]


def project_root(start: Path | None = None) -> Path:
    """Return the project root when called from the root or notebooks folder."""
    root = (start or Path.cwd()).resolve()
    if root.name == "notebooks":
        root = root.parent
    if not (root / "src" / "runners").is_dir():
        raise RuntimeError("Open the notebook from sep-prism-prediction or sep-prism-prediction/notebooks.")
    return root


def require_file(path: Path, purpose: str) -> Path:
    """Fail early with an understandable message when an expected artifact is absent."""
    if not path.is_file():
        raise FileNotFoundError(f"Missing {purpose}: {path}")
    return path
