from copy import deepcopy

from gr00t_flow2act.checkpoint import load_policy
from gr00t_flow2act.launch_finetune import Options, build_config
from gr00t_flow2act.tests.conftest import tiny_batch
from gr00t_flow2act.trainer import Flow2ActTrainer
import pytest
from torch.utils.data import IterableDataset
from transformers import TrainingArguments


class Batches(IterableDataset):
    seed = 42

    def __init__(self, batch):
        self.batch = batch

    def reset_seed(self, seed):
        self.seed = seed

    def __iter__(self):
        for _ in range(32):
            yield {"inputs": deepcopy(self.batch)}


@pytest.mark.parametrize("stage,accumulation", [("baseline", 1), ("motion3d", 2)])
def test_native_trainer_updates_logs_save_and_resume(make_model, tmp_path, stage, accumulation):
    model = make_model(stage)
    batch = tiny_batch(model.config, batch_size=1)
    config = build_config(
        Options(
            global_batch_size=accumulation, gradient_accumulation_steps=accumulation, num_gpus=1
        )
    )
    training = config.training
    args = TrainingArguments(
        output_dir=str(tmp_path),
        max_steps=2,
        per_device_train_batch_size=training.global_batch_size // training.num_gpus,
        gradient_accumulation_steps=training.gradient_accumulation_steps,
        learning_rate=training.learning_rate,
        lr_scheduler_type=training.lr_scheduler_type,
        lr_scheduler_kwargs=training.lr_scheduler_kwargs,
        warmup_ratio=training.warmup_ratio,
        save_steps=1,
        logging_steps=1,
        report_to="none",
        use_cpu=True,
        remove_unused_columns=False,
        disable_tqdm=True,
        dataloader_num_workers=0,
    )
    assert args.per_device_train_batch_size == 1
    assert training.accumulated_batch_size == accumulation
    trainer = Flow2ActTrainer(
        model=model, args=args, train_dataset=Batches(batch), data_collator=lambda x: x[0]
    )
    trainer.train()
    assert trainer.state.global_step == 2
    assert trainer.lr_scheduler.get_last_lr() == pytest.approx([5e-7, 5e-7])
    assert any("loss_action" in row for row in trainer.state.log_history)
    if stage == "motion3d":
        assert any("loss_motion_3d" in row for row in trainer.state.log_history)
    loaded = load_policy(tmp_path / "checkpoint-2")
    assert loaded.config.stage == stage
    resumed = Flow2ActTrainer(
        model=make_model(stage),
        args=args,
        train_dataset=Batches(batch),
        data_collator=lambda x: x[0],
    )
    resumed.train(resume_from_checkpoint=str(tmp_path / "checkpoint-1"))
    assert resumed.state.global_step == 2
    assert resumed.lr_scheduler.get_last_lr() == pytest.approx(trainer.lr_scheduler.get_last_lr())
    assert resumed.train_dataset.seed == 43
