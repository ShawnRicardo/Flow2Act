#!/usr/bin/env python

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import logging
import os
from pathlib import Path

from gr00t.configs.base_config import Config
from gr00t.configs.training.training_config import check_resume_compatibility
from gr00t.experiment.experiment import (
    _init_distributed_process_group,
    save_initial_actions_artifact,
    save_run_config_artifacts,
    setup_logging,
    warn_configs,
)
from gr00t.experiment.trainer import ProfCallback
from gr00t.experiment.utils import BestMetricCheckpointCallback, CheckpointFormatCallback
from gr00t.utils.dist_utils import run_on_rank0, run_or_wait_on_rank0
import torch
from transformers import TrainingArguments, set_seed
import wandb

from .pipeline import Gr00tN1d7Pipeline

# Use custom trainer that profiles data loading & forward times
from .trainer import Flow2ActTrainer as Gr00tTrainer


def run(config: Config):
    """Main training function."""
    setup_logging()
    warn_configs(config)
    check_resume_compatibility(config.training)

    global_rank = _init_distributed_process_group()

    # Setup
    if global_rank != 0:
        logging.getLogger().setLevel(logging.WARNING)
    logging.info(
        "Batch: effective GBS=%d, native global forward batch=%d, GA=%d, GPUs=%d",
        config.training.accumulated_batch_size,
        config.training.global_batch_size,
        config.training.gradient_accumulation_steps,
        config.training.num_gpus,
    )
    set_seed(config.data.seed)

    # Validate config
    config.validate()

    # Create output directory
    if config.training.experiment_name is None:
        output_dir = Path(config.training.output_dir)
        experiment_name = output_dir.name
    else:
        output_dir = Path(config.training.output_dir) / config.training.experiment_name
        experiment_name = config.training.experiment_name

    run_on_rank0(output_dir.mkdir, parents=True, exist_ok=True, label="output_dir.mkdir")

    save_cfg_dir = output_dir / "experiment_cfg"
    processor_dir = output_dir / "processor"

    # Rank-0-only write; wrapped so a rank-0 failure surfaces on every rank
    # instead of stranding peers at the next NCCL collective.
    run_on_rank0(
        save_run_config_artifacts,
        save_cfg_dir,
        output_dir,
        config,
        experiment_name,
    )

    # wandb.init does network I/O; wrap so a rank-0 failure can't strand peers.
    if config.training.use_wandb:
        with run_or_wait_on_rank0(label="wandb.init") as is_rank0:
            if is_rank0:
                config_dict = {
                    **config.__dict__,
                    "git_commit_hash": os.environ.get("GROOT_COMMIT_HASH", "unknown"),
                }

                wandb.init(
                    project=config.training.wandb_project,
                    name=experiment_name,
                    config=config_dict,
                    tags=[config.data.mode],
                )

    # Setup model training pipeline.
    pipeline = Gr00tN1d7Pipeline(config, save_cfg_dir)
    pipeline.setup()
    model = pipeline.return_model()
    train_dataset, eval_dataset = pipeline.return_dataset()
    data_collator = pipeline.return_collator()
    processor = pipeline.return_processor()
    # statistics.json here is read by Gr00tPolicy.from_pretrained at deploy time;
    # a torn write silently degrades inference, so gate + broadcast failures.
    run_on_rank0(processor.save_pretrained, processor_dir, label="processor.save_pretrained")

    # deepspeed config
    if config.training.num_gpus > 1 and not config.training.use_ddp:
        deepspeed_config = config.get_deepspeed_config()
    else:
        deepspeed_config = None

    # build_config converts CLI effective GBS to the native global forward batch.
    if config.training.per_gpu_batch_size is None:
        per_device_train_batch_size = config.training.global_batch_size // config.training.num_gpus
    else:
        per_device_train_batch_size = config.training.per_gpu_batch_size

    # Create training arguments
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        max_steps=config.training.max_steps,
        per_device_train_batch_size=per_device_train_batch_size,
        per_device_eval_batch_size=config.training.eval_batch_size,
        gradient_accumulation_steps=config.training.gradient_accumulation_steps,
        learning_rate=config.training.learning_rate,
        lr_scheduler_type=config.training.lr_scheduler_type,
        lr_scheduler_kwargs=config.training.lr_scheduler_kwargs,
        weight_decay=config.training.weight_decay,
        warmup_ratio=config.training.warmup_ratio,
        warmup_steps=config.training.warmup_steps,
        max_grad_norm=config.training.max_grad_norm,
        logging_steps=config.training.logging_steps,
        save_steps=config.training.save_steps,
        save_total_limit=config.training.save_total_limit,
        save_only_model=config.training.save_only_model,
        fp16=config.training.fp16,
        bf16=config.training.bf16,
        tf32=config.training.tf32,
        gradient_checkpointing=config.training.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim=config.training.optim,
        dataloader_num_workers=config.training.dataloader_num_workers,
        report_to="wandb" if config.training.use_wandb else "none",
        seed=config.data.seed,
        deepspeed=deepspeed_config,
        ddp_find_unused_parameters=False,
        ddp_bucket_cap_mb=config.training.ddp_bucket_cap_mb,
        eval_strategy=config.training.eval_strategy,
        eval_steps=config.training.eval_steps,
        batch_eval_metrics=True,
        remove_unused_columns=config.training.remove_unused_columns,
        ignore_data_skip=True,
    )

    # Create trainer
    trainer = Gr00tTrainer(
        teacher_weights_dir=config.model.teacher_weights_dir,
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        multiprocessing_context=config.data.multiprocessing_context,
    )

    trainer.add_callback(
        CheckpointFormatCallback(
            run_name=experiment_name,
            exp_cfg_dir=save_cfg_dir,
            processor_dir=processor_dir,
        )
    )

    if config.training.save_best_eval_metric_name != "":
        trainer.add_callback(
            BestMetricCheckpointCallback(
                metric_name=config.training.save_best_eval_metric_name,
                greater_is_better=config.training.save_best_eval_metric_greater_is_better,
                exp_cfg_dir=save_cfg_dir,
                trainer=trainer,
            )
        )

    if hasattr(train_dataset, "get_initial_actions"):
        run_on_rank0(save_initial_actions_artifact, train_dataset, save_cfg_dir)

    # Train
    logging.info("🚀 Starting training...")
    if config.training.enable_profiling:
        from functools import partial

        logging.info(f"{global_rank} Starting training with profiling...")

        def on_trace_ready_handler(trainer, profile_dir, prof):
            output_path = (
                profile_dir / f"trace_rank_{global_rank}_iter_{trainer.state.global_step}.json"
            )
            prof.export_chrome_trace(str(output_path))
            logging.info(f"Trace saved to {output_path}")

        profile_dir = output_dir / "profiling"
        run_on_rank0(profile_dir.mkdir, parents=True, exist_ok=True, label="profile_dir.mkdir")

        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ],
            schedule=torch.profiler.schedule(skip_first=10, wait=1, warmup=1, active=3, repeat=1),
            # profile_memory=True,
            with_stack=True,
            # record_shapes=True,
            on_trace_ready=partial(on_trace_ready_handler, trainer, profile_dir),
        ) as prof:
            trainer.add_callback(ProfCallback(prof=prof))
            trainer.train(resume_from_checkpoint=config.training.resume_from_checkpoint)
    else:
        trainer.train(resume_from_checkpoint=config.training.resume_from_checkpoint)

    # Save final model
    trainer.save_model()
    logging.info(f"Model saved to {output_dir}")

    if config.training.assert_loss_less_than is not None:
        final_loss = trainer.loss
        if final_loss.item() > config.training.assert_loss_less_than:
            raise AssertionError(
                f"Loss too high: {final_loss.item()} vs {config.training.assert_loss_less_than})"
            )

    # # Cleanup
    if hasattr(train_dataset, "close"):
        train_dataset.close()
    if eval_dataset is not None and hasattr(eval_dataset, "close"):
        eval_dataset.close()
    logging.info("Training completed!")
