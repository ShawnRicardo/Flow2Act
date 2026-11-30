"""Native GR00T normalization with shared full-FOV temporal image processing."""

from copy import copy

from gr00t.data.types import MessageType
from gr00t.model.gr00t_n1d7.processing_gr00t_n1d7 import Gr00tN1d7Processor
import numpy as np
import torch
from transformers.feature_extraction_utils import BatchFeature


class TemporalCollator:
    def __init__(self, native):
        self.native = native

    def __call__(self, samples):
        extra = {
            "history_vlm",
            "history_state",
            "history_valid",
            "history_ages",
            "teacher_images",
            "motion_2d",
            "motion_3d",
            "valid_2d",
            "valid_3d",
        }
        batch = self.native([{k: v for k, v in s.items() if k not in extra} for s in samples])[
            "inputs"
        ]
        lengths = {len(s.get("history_vlm", [])) for s in samples}
        if len(lengths) != 1:
            raise ValueError("A batch must have one memory length")
        count = lengths.pop()
        batch["history_inputs"] = [
            self.native([{"vlm_content": s["history_vlm"][j]} for s in samples])["inputs"]
            for j in range(count)
        ]
        for key in extra - {"history_vlm"}:
            if key in samples[0]:
                value = torch.from_numpy(np.stack([np.asarray(s[key]) for s in samples]))
                if key.startswith("motion_"):
                    # Trainer/DeepSpeed must not cast FP32 trajectory labels to BF16.
                    value = value.float().contiguous().view(torch.int32)
                batch[key] = value
        return BatchFeature({"inputs": batch})


class TemporalProcessor(Gr00tN1d7Processor):
    def __init__(self, *args, **kwargs):
        # Native from_pretrained ignores image overrides. Fix this experiment's
        # geometry here so both base initialization and saved reloads use full FOV.
        kwargs.update(
            image_crop_size=[256, 256],
            image_target_size=[256, 256],
            shortest_image_edge=None,
            crop_fraction=None,
            random_rotation_angle=None,
            use_albumentations=True,
            extra_augmentation_config=None,
            letter_box_transform=False,
        )
        # The pretrained processor also carries unrelated humanoid contracts
        # (including a 50-step one). This isolated experiment serves LIBERO only.
        configs = kwargs.get("modality_configs", {})
        if "libero_sim" not in configs:
            raise ValueError("The experiment processor requires LIBERO modalities")
        kwargs["modality_configs"] = {"libero_sim": configs["libero_sim"]}
        if kwargs.get("statistics") is not None:
            kwargs["statistics"] = {
                k: v for k, v in kwargs["statistics"].items() if k == "libero_sim"
            }
        super().__init__(*args, **kwargs)
        self._collator = TemporalCollator(self._collator)

    def process_sequence(self, contents, valid, ages):
        """Apply one native ReplayCompose to all views and past decisions."""
        current = contents[0]
        combined = copy(current)
        views = self.modality_configs[current.embodiment.value]["video"].modality_keys
        combined.images = {view: [item.images[view][0] for item in contents] for view in views}
        result = super().__call__([{"type": MessageType.EPISODE_STEP.value, "content": combined}])
        all_images = result["vlm_content"]["images"]
        language = result["vlm_content"]["conversation"][0]["content"][-1]["text"]
        groups = []
        for i in range(len(contents)):
            images = np.stack(
                [np.asarray(img).transpose(2, 0, 1) for img in all_images[2 * i : 2 * i + 2]]
            )
            groups.append(self._apply_vlm_processing(images, language)["vlm_content"])
        result["vlm_content"] = groups[0]
        result["history_vlm"] = groups[1:]
        states = []
        state_keys = self.modality_configs[current.embodiment.value]["state"].modality_keys
        for item, keep in zip(contents[1:], valid, strict=True):
            normalized = self.state_action_processor.apply_state(
                item.states, current.embodiment.value
            )
            state = np.concatenate([normalized[k] for k in state_keys], -1)[0]
            padded = np.pad(state, (0, self.max_state_dim - len(state))).astype(np.float32)
            states.append(padded if keep else np.zeros_like(padded))
        result["history_state"] = np.asarray(states, dtype=np.float32).reshape(
            -1, self.max_state_dim
        )
        result["history_valid"] = np.asarray(valid, dtype=np.bool_)
        result["history_ages"] = np.asarray(ages, dtype=np.int64)
        return result
