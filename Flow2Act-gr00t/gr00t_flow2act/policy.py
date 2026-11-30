"""Stateless server policy; decision histories belong to each rollout client."""

from pathlib import Path

from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.policy.gr00t_policy import Gr00tPolicy, _rec_to_dtype
from gr00t.policy.policy import BasePolicy
import numpy as np
import torch

from .checkpoint import load_policy
from .processing import TemporalProcessor


def nested_observation(observation, modalities):
    if "video" in observation:
        return observation
    result = {}
    for modality in ("video", "state", "language"):
        result[modality] = {}
        for key in modalities[modality].modality_keys:
            name = key if modality == "language" else f"{modality}.{key}"
            if name not in observation and key == "task":
                name = "annotation.human.coarse_action"
            result[modality][key] = observation[name]
    return result


def validate_history(decision, config):
    step = decision["decision_step"]
    if (
        isinstance(step, bool)
        or not isinstance(step, int)
        or step < 0
        or step % config.execute_horizon
    ):
        raise ValueError("Decision step must follow the checkpoint execution cadence")
    expected = [
        step - config.execute_horizon * j
        for j in range(1, config.memory_length)
        if step >= config.execute_horizon * j
    ]
    records = decision["history"]
    if len(records) != len(expected):
        raise ValueError("History must contain every available trained decision offset")
    for record, expected_step in zip(records, expected, strict=True):
        if record["decision_step"] != expected_step:
            raise ValueError("History step differs from t - execute_horizon*j")
        if (
            record.get("env_id") != decision["env_id"]
            or record.get("episode_id") != decision["episode_id"]
        ):
            raise ValueError("History crossed an environment or episode")


class Flow2ActPolicy(Gr00tPolicy):
    def __init__(self, model_path, *, device="cuda:0", strict=True):
        BasePolicy.__init__(self, strict=strict)
        self.model = load_policy(model_path).eval().to(device=device, dtype=torch.bfloat16)
        processor_path = Path(model_path) / "processor"
        if not processor_path.is_dir():
            # Trainer checkpoints save the processor next to the model weights.
            processor_path = Path(model_path)
        self.processor = TemporalProcessor.from_pretrained(processor_path)
        self.processor.eval()
        self.embodiment_tag = EmbodimentTag.LIBERO_PANDA
        self.modality_configs = self.processor.get_modality_configs()[self.embodiment_tag.value]
        self.language_key = self.modality_configs["language"].modality_keys[0]
        self.collate_fn = self.processor.collator

    def metadata(self):
        config = self.model.config
        return {
            key: getattr(config, key)
            for key in (
                "stage",
                "memory_length",
                "supervised_action_horizon",
                "future_horizon",
                "execute_horizon",
            )
        }

    def _get_action(self, observation, options=None):
        observations = self._unbatch_observation(observation)
        config = self.model.config
        decisions = (options or {}).get("decisions")
        if decisions is None:
            if config.memory_length > 1:
                raise ValueError("Memory policy requires client-owned decision history in options")
            decisions = [
                {"env_id": i, "episode_id": 0, "decision_step": 0, "history": []}
                for i in range(len(observations))
            ]
        if len(decisions) != len(observations):
            raise ValueError("Every batched environment needs its own decision history")
        samples, states = [], []
        for obs, decision in zip(observations, decisions, strict=True):
            validate_history(decision, config)
            current = self._to_vla_step_data(obs)
            contents = [current]
            for record in decision["history"]:
                old = nested_observation(record["observation"], self.modality_configs)
                contents.append(self._to_vla_step_data(old))
            valid = [True] * (len(contents) - 1)
            ages = [decision["decision_step"] - r["decision_step"] for r in decision["history"]]
            while len(contents) < config.memory_length:
                contents.append(current)
                valid.append(False)
                ages.append(0)
            samples.append(self.processor.process_sequence(contents, valid, ages))
            states.append(current.states)
        batch = _rec_to_dtype(self.collate_fn(samples), torch.bfloat16)
        with torch.inference_mode():
            prediction = self.model.get_action(**batch)["action_pred"].float().cpu().numpy()
        batched_states = {
            key: np.stack([s[key] for s in states])
            for key in self.modality_configs["state"].modality_keys
        }
        action = self.processor.decode_action(prediction, self.embodiment_tag, batched_states)
        return {key: value.astype(np.float32) for key, value in action.items()}, {}
