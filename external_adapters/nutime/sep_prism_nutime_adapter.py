"""Minimal NuTime checkpoint adapter used by the SEP-PRISM experiment.

NuTime itself is an external dependency and must be cloned separately.  This
adapter performs only the project-specific tasks required to expose its
128-dimensional representation: build the published architecture, load the
published checkpoint strictly (apart from its discarded classification head),
and replace that head with ``Identity``.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn


def _call(factory, config):
    """Support the two factory signatures used by NuTime releases."""
    data = SimpleNamespace(samples=None, targets=None)
    for arguments in ((config, data), (config,)):
        try:
            return factory(*arguments)
        except TypeError:
            continue
    raise RuntimeError(f"Could not construct NuTime object from {factory.__name__}.")


class NuTimeBackbone(nn.Module):
    """NuTime encoder whose classifier is replaced by an identity mapping."""

    output_features = 128

    def __init__(self, initialization: str, nutime_root: str | Path, sequence_length: int = 288):
        super().__init__()
        if initialization not in {"pretrained", "random"}:
            raise ValueError("initialization must be 'pretrained' or 'random'.")
        if sequence_length != 288:
            raise ValueError("The SEP-PRISM NuTime experiment supports only the checkpoint's 288-step input.")

        root = Path(nutime_root).expanduser().resolve()
        config_path = root / "configs" / "demo_ft_epilepsy.json"
        checkpoint_path = root / "ckpt" / "checkpoint_bias9.pth"
        if not config_path.is_file():
            raise FileNotFoundError(f"NuTime configuration not found: {config_path}")
        if initialization == "pretrained" and not checkpoint_path.is_file():
            raise FileNotFoundError(f"NuTime checkpoint not found: {checkpoint_path}")

        # These imports deliberately resolve from the separately installed
        # NuTime repository.  The experiment runner sets its src/ directory
        # ahead of SEP-PRISM's own src/ package before importing this adapter.
        from src.config import Config
        from src.models.build import get_model
        from src.models.encoders.build import get_encoder

        config = Config()
        with config_path.open(encoding="utf-8") as handle:
            settings = json.load(handle)
        settings.update({
            "model_series_size": sequence_length,
            "transform_size": sequence_length,
            "num_channels": 1,
            "num_classes": 2,
            "pretrained_model": False,
            "freeze_backbone": False,
        })
        for name, value in settings.items():
            setattr(config, name, value)

        self.model = nn.Sequential(_call(get_encoder, config), _call(get_model, config))
        if initialization == "pretrained":
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            state_dict = checkpoint.get("state_dict", checkpoint)
            state_dict = {
                key.removeprefix("backbone."): value for key, value in state_dict.items()
            }
            model_state = self.model.state_dict()
            missing = [key for key in model_state if key not in state_dict]
            mismatched = [
                key for key in model_state
                if key in state_dict and state_dict[key].shape != model_state[key].shape
            ]
            allowed_missing = {"1.fc.weight", "1.fc.bias"}
            if not set(missing).issubset(allowed_missing) or mismatched:
                raise RuntimeError(
                    "NuTime checkpoint does not match the expected architecture: "
                    f"missing={missing}, shape_mismatch={mismatched}"
                )
            self.model.load_state_dict(
                {key: value for key, value in state_dict.items() if key in model_state},
                strict=False,
            )

        # ``get_model`` provides the task head.  Replacing it exposes the
        # CLS representation used by the frozen Ridge probe.
        self.model[1].fc = nn.Identity()

