"""Causal suffix prefill using the installed Qwen3-VL vision/text modules.

The image replacement, DeepStack and MRoPE operations follow Transformers
4.57.3. The pretrained modules and their state-dict names remain unchanged.
"""

from contextlib import contextmanager

import torch
from torch.nn import functional as F
from transformers.feature_extraction_utils import BatchFeature


@contextmanager
def capture_taps(backbone, taps):
    captured = {}
    handles = []
    for index in taps:

        def capture(module, args, output, index=index):
            captured[index] = output

        handles.append(backbone.model.language_model.layers[index].register_forward_hook(capture))
    try:
        yield captured
    finally:
        for handle in handles:
            handle.remove()


def encode(backbone, inputs, *, taps=(), suffix=None, suffix_mask=None):
    backbone.set_frozen_modules_to_eval_mode()
    keys = ("input_ids", "attention_mask", "pixel_values", "image_grid_thw")
    native = {key: inputs[key] for key in keys}
    last_layer = len(backbone.model.language_model.layers) - 1
    requested = tuple(sorted(set(taps) | ({last_layer} if suffix is not None else set())))
    with capture_taps(backbone, requested) as captured:
        if suffix is None:
            result = backbone(BatchFeature(native))
            result["tap_hidden"] = tuple(captured[i] for i in taps)
            result["prefix_length"] = inputs["input_ids"].shape[1]
            return result

        # Qwen3VLForConditionalGeneration.model owns the native vision/text modules.
        model = backbone.model.model
        ids, mask = native["input_ids"], native["attention_mask"]
        embeds = model.get_input_embeddings()(ids)
        image_features, deepstack = model.get_image_features(
            native["pixel_values"], native["image_grid_thw"]
        )
        image_features = torch.cat(image_features).to(embeds)
        placeholders, _ = model.get_placeholder_mask(ids, embeds, image_features=image_features)
        embeds = embeds.masked_scatter(placeholders, image_features)
        visual_mask = placeholders[..., 0]
        positions, _ = model.get_rope_index(ids, native["image_grid_thw"], attention_mask=mask)
        prefix_length = embeds.shape[1]
        if (
            suffix.ndim != 3
            or suffix.shape[0] != embeds.shape[0]
            or suffix.shape[2] != embeds.shape[2]
        ):
            raise ValueError("Suffix must be [B,K,VLM_hidden]")
        if suffix_mask.shape != suffix.shape[:2]:
            raise ValueError("Suffix mask must match suffix tokens")
        suffix_mask = suffix_mask.bool()
        maximum = positions.masked_fill(~mask.bool()[None], -1).amax(dim=(0, 2))
        suffix_positions = maximum[:, None] + suffix_mask.long().cumsum(-1)
        suffix_positions = suffix_positions.masked_fill(~suffix_mask, 0)
        positions = torch.cat((positions, suffix_positions[None].expand(3, -1, -1)), -1)
        embeds = torch.cat((embeds, torch.where(suffix_mask[..., None], suffix, 0).to(embeds)), 1)
        mask = torch.cat((mask, suffix_mask.to(mask.dtype)), 1)
        visual_mask = F.pad(visual_mask, (0, suffix.shape[1]), value=False)
        model.language_model(
            inputs_embeds=embeds,
            attention_mask=mask,
            position_ids=positions,
            visual_pos_masks=visual_mask,
            deepstack_visual_embeds=deepstack,
            use_cache=False,
            return_dict=True,
        )
    return BatchFeature(
        {
            # GR00T consumes output_hidden_states[-1], captured before final RMSNorm
            # by Transformers 4.57.3, rather than Qwen's normalized last_hidden_state.
            "backbone_features": captured[last_layer],
            "backbone_attention_mask": mask.bool(),
            "image_mask": visual_mask,
            "tap_hidden": tuple(captured[i] for i in taps),
            "prefix_length": prefix_length,
            "position_ids": positions,
        }
    )


def image_grids(backbone, inputs, hidden):
    batch, prefix = inputs["input_ids"].shape
    grid = inputs["image_grid_thw"]
    merge = backbone.model.model.visual.spatial_merge_size
    if grid.shape[0] != batch * 2:
        raise ValueError("LIBERO requires ordered main and wrist images")
    image_mask = inputs["input_ids"] == backbone.model.config.image_token_id
    rows = []
    for b in range(batch):
        tokens = hidden[b, :prefix][image_mask[b]]
        views, start = [], 0
        for v in range(2):
            t, h, w = map(int, grid[b * 2 + v].tolist())
            if t != 1 or h % merge or w % merge:
                raise ValueError("Expected single-image grids divisible by spatial_merge_size")
            h, w = h // merge, w // merge
            views.append(tokens[start : start + h * w].reshape(h, w, -1))
            start += h * w
        if start != tokens.shape[0]:
            raise ValueError("Image placeholders disagree with native patch grids")
        rows.append(torch.stack(views))
    return torch.stack(rows)


def action_context(encoded, future_horizon):
    """Expose only current prefix and contextualized future queries to DiT."""
    prefix = encoded["prefix_length"]
    hidden = encoded["backbone_features"]
    indices = torch.cat(
        (
            torch.arange(prefix, device=hidden.device),
            torch.arange(hidden.shape[1] - future_horizon, hidden.shape[1], device=hidden.device),
        )
    )
    return BatchFeature(
        {
            key: encoded[key].index_select(1, indices)
            for key in ("backbone_features", "backbone_attention_mask", "image_mask")
        }
    )
