"""Training-only extensions kept separate from the official GR00T defaults."""

from dataclasses import dataclass, field

from gr00t.configs.training.training_config import TrainingConfig


@dataclass
class Flow2ActTrainingConfig(TrainingConfig):
    # A dataclass field keeps scheduler arguments in the native YAML artifacts.
    lr_scheduler_kwargs: dict[str, float] = field(default_factory=dict)
