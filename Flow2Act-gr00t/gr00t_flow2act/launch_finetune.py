"""Fine-tune Flow2Act GR00T via the native Trainer."""

from copy import deepcopy
from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import subprocess

from gr00t.configs.base_config import get_default_config
from gr00t.configs.finetune_config import FinetuneConfig
from gr00t.data.embodiment_tags import EmbodimentTag
import tyro

from .config import Gr00tFlow2ActConfig
from .data import SUITES
from .training_config import Flow2ActTrainingConfig


REPO = Path(__file__).resolve().parents[1]


@dataclass
class Options(FinetuneConfig):
    tune_llm: bool = True
    tune_visual: bool = True
    color_jitter_params: dict[str, float] | None = field(
        default_factory=lambda: {"brightness": 0.3, "contrast": 0.4, "saturation": 0.5, "hue": 0.08}
    )
    base_model_path: str = str(REPO / "checkpoints/GR00T-N1.7-3B")
    vlm_path: str = str(REPO / "checkpoints/Cosmos-Reason2-2B")
    dataset_root: str = str(REPO / "data/libero_lerobot")
    dataset_path: str = ""
    embodiment_tag: str = "LIBERO_PANDA"
    output_dir: str = str(REPO / "results/train/Flow2Act/libero4mix/motion3d-L1")
    stage: tyro.conf.Suppress[str] = "motion3d"
    memory_length: int | None = None
    future_horizon: int = 10
    execute_horizon: int = 10
    supervised_action_horizon: int = 16
    teacher_weights_dir: str = str(REPO / "checkpoints/da3_flow2act")
    motion_cache_root: str = str(REPO / "data/libero4mix_motion3d_flow2act")
    geo_loss_weight: float = 0.02
    motion_2d_loss_weight: float = 1.0
    motion_3d_loss_weight: float = 0.1
    global_batch_size: int = 256
    """Effective global batch per optimizer update, AFTER gradient accumulation."""
    gradient_accumulation_steps: int = 1
    """Microbatches per optimizer update; per-device batch = GBS / GA / num_gpus."""
    min_learning_rate: float = 5e-7
    """Absolute learning rate at the end of cosine decay; warmup still starts at zero."""
    max_steps: int = 30000
    save_steps: int = 5000
    dataloader_num_workers: int = 4
    seed: int = 42
    resume_checkpoint: str | None = None
    use_ddp: bool = False
    gradient_checkpointing: bool = False
    logging_steps: int = 10

    def __post_init__(self):
        if (
            not math.isfinite(self.learning_rate)
            or self.learning_rate <= 0
            or not 0 <= self.min_learning_rate <= self.learning_rate
        ):
            raise ValueError(
                "Require learning_rate > 0 and 0 <= min_learning_rate <= learning_rate"
            )
        # The parent CLI warns using the official pre-accumulation convention.
        for key in ("global_batch_size", "gradient_accumulation_steps", "num_gpus"):
            if getattr(self, key) < 1:
                raise ValueError(f"{key} must be positive")
        if self.global_batch_size % (self.num_gpus * self.gradient_accumulation_steps):
            raise ValueError(
                "Effective global_batch_size must be divisible by "
                "num_gpus * gradient_accumulation_steps"
            )


def build_config(options):
    resume_checkpoint = options.resume_checkpoint
    if options.resume_from_checkpoint and not resume_checkpoint:
        from transformers.trainer_utils import get_last_checkpoint

        resume_checkpoint = get_last_checkpoint(options.output_dir)
        if resume_checkpoint is None:
            raise FileNotFoundError(f"No native checkpoint in {options.output_dir}")
    input_keys = ["base_model_path", "vlm_path", "dataset_root"]
    if options.stage != "baseline":
        input_keys.append("teacher_weights_dir")
    if options.stage in ("motion2d", "motion3d"):
        input_keys.append("motion_cache_root")
    if options.resume_checkpoint:
        input_keys.append("resume_checkpoint")
    for key in input_keys:
        if not Path(getattr(options, key)).is_absolute():
            raise ValueError(f"{key} must be an absolute path")
    if options.dataset_path:
        raise ValueError("Use --dataset-root containing the four named LIBERO suites")
    if options.embodiment_tag != "LIBERO_PANDA" or options.modality_config_path is not None:
        raise ValueError("This experiment uses the official LIBERO_PANDA contract")
    base = Path(options.base_model_path)
    config_path = Path(resume_checkpoint) if resume_checkpoint else base
    values = json.loads((config_path / "config.json").read_text())
    for key in ("model_type", "architectures", "auto_map", "_name_or_path"):
        values.pop(key, None)
    experiment = {
        key: getattr(options, key)
        for key in (
            "stage",
            "memory_length",
            "future_horizon",
            "execute_horizon",
            "supervised_action_horizon",
            "teacher_weights_dir",
            "motion_cache_root",
            "geo_loss_weight",
            "motion_2d_loss_weight",
            "motion_3d_loss_weight",
        )
    }
    values.update(experiment)
    if not Path(options.vlm_path).is_dir():
        raise FileNotFoundError(options.vlm_path)
    values["model_name"] = options.vlm_path
    # Preserve pretrained dimensions/depths, with explicit experiment tuning flags.
    for key in (
        "tune_llm",
        "tune_visual",
        "tune_projector",
        "tune_diffusion_model",
        "state_dropout_prob",
        "use_percentiles",
    ):
        values[key] = getattr(options, key)
    values.update(
        image_crop_size=[256, 256],
        image_target_size=[256, 256],
        shortest_image_edge=None,
        crop_fraction=None,
        random_rotation_angle=None,
        color_jitter_params=options.color_jitter_params,
        extra_augmentation_config=None,
        letter_box_transform=False,
        use_albumentations_transforms=True,
        use_relative_action=True,
        backbone_trainable_params_fp32=True,
        load_bf16=False,
    )
    config = get_default_config()
    config.training = Flow2ActTrainingConfig(
        **vars(config.training),
        lr_scheduler_kwargs={"min_lr": options.min_learning_rate},
    )
    config.training.lr_scheduler_type = "cosine_with_min_lr"
    config.model = Gr00tFlow2ActConfig(**values)
    config.data.modality_configs = deepcopy(config.data.modality_configs)
    config.data.modality_configs[EmbodimentTag.LIBERO_PANDA.value]["action"].delta_indices = list(
        range(options.supervised_action_horizon)
    )
    config.data.datasets = []
    from gr00t.configs.data.data_config import SingleDatasetConfig

    paths = [str(Path(options.dataset_root) / suite) for suite in SUITES]
    for path in paths:
        if not Path(path).is_dir():
            raise FileNotFoundError(path)
    config.data.datasets = [
        SingleDatasetConfig(
            dataset_paths=paths, mix_ratio=1.0, embodiment_tag=EmbodimentTag.LIBERO_PANDA.value
        )
    ]
    for key in ("shard_size", "episode_sampling_rate", "num_shards_per_epoch", "ds_weights_alpha"):
        setattr(config.data, key, getattr(options, key))
    config.data.seed = options.seed
    for key in (
        "gradient_accumulation_steps",
        "dataloader_num_workers",
        "learning_rate",
        "output_dir",
        "save_steps",
        "save_total_limit",
        "num_gpus",
        "use_wandb",
        "max_steps",
        "weight_decay",
        "warmup_ratio",
        "wandb_project",
        "save_only_model",
        "skip_weight_loading",
        "use_ddp",
        "gradient_checkpointing",
        "logging_steps",
    ):
        setattr(config.training, key, getattr(options, key))
    # Adapt the experiment's effective GBS once at the native framework boundary.
    # Native TrainingConfig/Trainer still receive the global batch per microstep.
    config.training.global_batch_size = (
        options.global_batch_size // options.gradient_accumulation_steps
    )
    config.training.start_from_checkpoint = str(config_path)
    config.training.resume_from_checkpoint = resume_checkpoint or False
    config.training.optim = "adamw_torch"
    config.load_config_path = None
    return config


def validate_output(path, resume=False):
    path = Path(path)
    resolved = path.resolve()
    protected = {REPO.resolve(), *REPO.resolve().parents}
    protected.update(
        (REPO / name).resolve() for name in ("results", "results/train", "results/smoke")
    )
    defaults = Options()
    inputs = [(REPO / name).resolve() for name in ("data", "checkpoints")]
    inputs.extend(
        Path(getattr(defaults, key)).resolve()
        for key in (
            "base_model_path",
            "vlm_path",
            "dataset_root",
            "teacher_weights_dir",
            "motion_cache_root",
        )
    )
    if (
        not path.is_absolute()
        or path.is_symlink()
        or resolved in protected
        or any(
            resolved == root or root in resolved.parents or resolved in root.parents
            for root in inputs
        )
    ):
        raise ValueError("Use an absolute, specific experiment output directory")
    if path.exists() and not path.is_dir():
        raise ValueError(f"Output is not a directory: {path}")
    if path.exists() and any(path.iterdir()) and not resume:
        raise FileExistsError(
            f"Output directory is not empty: {path}; choose a new directory or explicit resume"
        )


def main():
    options = tyro.cli(Options)
    options.stage = "motion3d"
    validate_output(
        options.output_dir,
        options.resume_checkpoint
        or options.resume_from_checkpoint
        or int(os.environ.get("RANK", "0")) != 0,
    )
    config = build_config(options)
    cfg = config.model.stage_config()
    if (
        cfg.has_static
        and not (
            Path(options.teacher_weights_dir) / "da3_anyview_giant_track4world_flow2act.safetensors"
        ).is_file()
    ):
        raise FileNotFoundError(options.teacher_weights_dir)
    if cfg.has_motion:
        from .cache import MotionCacheFlow2Act

        MotionCacheFlow2Act(options.motion_cache_root, cfg.future_horizon, cfg.has_3d)
    output = Path(options.output_dir)
    os.umask(0)
    output.mkdir(parents=True, exist_ok=True)
    output.chmod(0o777)
    from .experiment import run

    try:
        run(config)
    finally:
        # Preserve an original training exception if permission cleanup also fails.
        import sys

        training_failed = sys.exc_info()[0] is not None
        result = subprocess.run(
            [
                "find",
                "-P",
                str(output),
                "-xdev",
                "(",
                "-type",
                "d",
                "-o",
                "-type",
                "f",
                ")",
                "-exec",
                "chmod",
                "0777",
                "--",
                "{}",
                "+",
            ]
        )
        if result.returncode and not training_failed:
            raise RuntimeError("Failed to finalize experiment output permissions")


if __name__ == "__main__":
    main()
