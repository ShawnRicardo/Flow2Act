"""Explicit initialization allowance for new modules; strict experiment reloads."""

import json
from pathlib import Path

from .config import Gr00tFlow2ActConfig
from .model import Gr00tFlow2Act


def load_policy(path, config=None, *, transformers_loading_kwargs=None, skip_weight_loading=False):
    path = Path(path)
    original = json.loads((path / "config.json").read_text())
    experiment = original.get("model_type") == Gr00tFlow2ActConfig.model_type
    if config is None:
        if not experiment:
            raise ValueError("Inference requires an experiment checkpoint, not a pretrained base")
        config = Gr00tFlow2ActConfig.from_pretrained(path)
    if experiment:
        for key in (
            "stage",
            "memory_length",
            "future_horizon",
            "execute_horizon",
            "supervised_action_horizon",
            "student_taps",
            "select_layer",
        ):
            saved, requested = original[key], getattr(config, key)
            if isinstance(requested, tuple):
                requested = list(requested)
            if saved != requested:
                raise ValueError(
                    f"Experiment checkpoint mismatch for {key}: {saved} != {requested}"
                )
    loading_kwargs = transformers_loading_kwargs or {}
    if skip_weight_loading:
        return Gr00tFlow2Act(config, transformers_loading_kwargs=loading_kwargs)
    model, info = Gr00tFlow2Act.from_pretrained(
        path,
        config=config,
        output_loading_info=True,
        transformers_loading_kwargs=loading_kwargs,
        **loading_kwargs,
    )
    missing = info.get("missing_keys", [])
    allowed = [] if experiment else [k for k in missing if k.startswith("geo_motion.")]
    unexpected = info.get("unexpected_keys", [])
    mismatched = info.get("mismatched_keys", [])
    errors = info.get("error_msgs", [])
    if set(missing) != set(allowed) or unexpected or mismatched or errors:
        raise RuntimeError(
            f"Checkpoint mismatch: missing={missing}, unexpected={unexpected}, "
            f"mismatched={mismatched}, errors={errors}"
        )
    return model
