"""Frozen, rank-local DA3-Giant teacher. No depth head or policy state entries."""

from pathlib import Path

from safetensors import safe_open
import torch
from torch import nn
from torch.nn import functional as F

from .da3.da3_dinov2_flow2act import DinoV2_flow2act


class FrozenDA3Teacher(nn.Module):
    def __init__(self, weights_dir, device):
        super().__init__()
        device = torch.device(device)
        with torch.random.fork_rng(devices=[device.index or 0] if device.type == "cuda" else []):
            with torch.device("meta"):
                self.backbone = DinoV2_flow2act(
                    name="vitg",
                    out_layers=[19, 27, 33, 39],
                    alt_start=13,
                    qknorm_start=13,
                    rope_start=13,
                    cat_token=True,
                )
            self.backbone.to_empty(device=device)
            path = Path(weights_dir)
            if path.is_dir():
                path = path / "da3_anyview_giant_track4world_flow2act.safetensors"
            state = self.backbone.state_dict()
            with safe_open(path, framework="pt", device="cpu") as handle:
                if set(state) != set(handle.keys()):
                    raise ValueError("DA3 backbone keys do not match the supplied teacher weights")
                with torch.no_grad():
                    for key, destination in state.items():
                        value = handle.get_tensor(key)
                        if value.shape != destination.shape:
                            raise ValueError(f"DA3 shape mismatch: {key}")
                        destination.copy_(value)
        self.eval().requires_grad_(False)

    def train(self, mode=True):
        return super().train(False)

    @torch.no_grad()
    def forward(self, images):
        if images.dtype != torch.uint8 or images.ndim != 5 or images.shape[1:3] != (2, 3):
            raise ValueError("DA3 requires unaugmented uint8 [B,2,3,H,W] RGB")
        device = next(self.parameters()).device
        parts = [[], [], [], []]
        for raw in images.split(1):
            rgb = F.interpolate(
                raw.flatten(0, 1).to(device).float() / 255,
                (252, 252),
                mode="bilinear",
                align_corners=False,
                antialias=True,
            ).clamp(0, 1)
            mean = rgb.new_tensor((0.485, 0.456, 0.406))[None, :, None, None]
            std = rgb.new_tensor((0.229, 0.224, 0.225))[None, :, None, None]
            with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                pyramid, _ = self.backbone(
                    ((rgb - mean) / std)[None],
                    cam_token=None,
                    export_feat_layers=[],
                    ref_view_strategy="first",
                )
            for values, entry in zip(parts, pyramid, strict=True):
                feature = entry[0]
                if feature.shape != (1, 2, 324, 3072):
                    raise ValueError(f"Unexpected DA3 feature shape: {feature.shape}")
                values.append(feature.reshape(1, 2, 18, 18, 3072).detach())
        return tuple(torch.cat(values) for values in parts)
