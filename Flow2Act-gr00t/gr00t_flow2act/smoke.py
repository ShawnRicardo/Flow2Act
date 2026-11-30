"""One real LIBERO observation, pretrained GR00T, DA3/cache, forward/backward.

This deliberately performs no optimizer update and makes no target-batch claim.
It is a development check, never part of the production launch script.
"""

from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess
import sys

from gr00t.data.embodiment_tags import EmbodimentTag
import torch
import tyro

from .checkpoint import load_policy
from .data import SUITES, TemporalDataset
from .launch_finetune import Options as TrainOptions, build_config, validate_output
from .processing import TemporalProcessor
from .teacher import FrozenDA3Teacher


@dataclass
class Options:
    output_dir: str
    stage: tyro.conf.Suppress[str] = "motion3d"
    device: str = "cuda:0"
    backward: bool = True
    episode_index: int = 0
    frame_index: int = 20


def main():
    options = tyro.cli(Options)
    validate_output(options.output_dir)
    output = Path(options.output_dir)
    os.umask(0)
    output.mkdir(parents=True, exist_ok=True)
    output.chmod(0o777)
    try:
        cfg = build_config(TrainOptions(stage="motion3d"))
        print("Constructing real processor/dataset", flush=True)
        processor = TemporalProcessor.from_pretrained(
            cfg.training.start_from_checkpoint,
            model_name=cfg.model.model_name,
            modality_configs=cfg.data.modality_configs,
            image_crop_size=[256, 256],
            image_target_size=[256, 256],
            use_relative_action=True,
            state_dropout_prob=cfg.model.state_dropout_prob,
            transformers_loading_kwargs={"local_files_only": True},
        )
        dataset = TemporalDataset(
            dataset_path=Path(TrainOptions().dataset_root) / SUITES[0],
            embodiment_tag=EmbodimentTag.LIBERO_PANDA,
            modality_configs=cfg.data.modality_configs["libero_sim"],
            stage_config=cfg.model.stage_config(),
            motion_cache_root=cfg.model.motion_cache_root,
        )
        processor.set_statistics({"libero_sim": dataset.get_dataset_statistics()})
        dataset.set_processor(processor)
        episode = dataset.episode_loader[options.episode_index]
        sample = dataset.temporal_datapoint(episode, options.frame_index, options.episode_index)
        batch = processor.collator([sample])["inputs"]
        print("Loading full pretrained policy with strict base-key checks", flush=True)
        model = load_policy(
            cfg.training.start_from_checkpoint,
            cfg.model,
            transformers_loading_kwargs={"local_files_only": True},
        ).to(options.device)
        print("Policy loaded", flush=True)
        if cfg.model.stage_config().has_static:
            teacher = FrozenDA3Teacher(cfg.model.teacher_weights_dir, options.device)
            print("Frozen DA3 loaded; computing joint-view targets", flush=True)
            batch["teacher_features"] = teacher(batch.pop("teacher_images"))
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.train()
        with torch.autocast(
            "cuda", dtype=torch.bfloat16, enabled=options.device.startswith("cuda")
        ):
            losses = model(batch)
        print("Forward loss:", losses["loss"].item(), flush=True)
        if options.backward:
            losses["loss"].backward()
            for name, parameter in model.named_parameters():
                if parameter.requires_grad:
                    if parameter.grad is None:
                        raise AssertionError(f"Unused trainable parameter: {name}")
                    if not torch.isfinite(parameter.grad).all():
                        raise FloatingPointError(f"Nonfinite gradient: {name}")
            print("Backward gradients finite", flush=True)
        result = {
            key: value.detach().float().item()
            for key, value in losses.items()
            if key == "loss" or key.startswith(("loss_", "metric_"))
        }
        result.update(
            stage=options.stage,
            memory_length=cfg.model.memory_length,
            backward=options.backward,
            optimizer_updates=0,
            batch_size=1,
        )
        if options.device.startswith("cuda"):
            result["max_memory_allocated_bytes"] = torch.cuda.max_memory_allocated()
        path = output / "smoke.json"
        path.write_text(json.dumps(result, indent=2))
        path.chmod(0o777)
        print(json.dumps(result, indent=2), flush=True)
    finally:
        failed = sys.exc_info()[0] is not None
        status = subprocess.run(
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
        ).returncode
        if status and not failed:
            raise RuntimeError("Failed to finalize smoke permissions")


if __name__ == "__main__":
    main()
