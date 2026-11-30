from gr00t.configs.training.training_config import TrainingConfig
from gr00t.experiment.experiment import save_run_config_artifacts
from gr00t_flow2act.launch_finetune import Options, build_config
from gr00t_flow2act.trainer import Flow2ActTrainer
import pytest
from transformers import TrainingArguments
import yaml


@pytest.mark.parametrize("peak,minimum", [(1e-4, 5e-7), (2e-4, 5e-7), (1e-4, 1e-6)])
def test_native_cosine_keeps_warmup_and_reaches_absolute_minimum(
    make_model, tmp_path, peak, minimum
):
    config = build_config(Options(learning_rate=peak, min_learning_rate=minimum, max_steps=40000))
    training = config.training
    args = TrainingArguments(
        output_dir=str(tmp_path),
        max_steps=training.max_steps,
        learning_rate=training.learning_rate,
        warmup_ratio=training.warmup_ratio,
        lr_scheduler_type=training.lr_scheduler_type,
        lr_scheduler_kwargs=training.lr_scheduler_kwargs,
        report_to="none",
        use_cpu=True,
    )
    trainer = Flow2ActTrainer(model=make_model("baseline"), args=args)
    trainer.create_optimizer_and_scheduler(num_training_steps=40000)
    scheduler = trainer.lr_scheduler
    assert args.get_warmup_steps(40000) == 2000
    for group, factor in zip(trainer.optimizer.param_groups, scheduler.lr_lambdas, strict=True):

        def lr(step):
            return group["initial_lr"] * factor(step)

        assert lr(0) == 0  # The requested nonzero endpoint does not change warmup.
        assert lr(1000) == pytest.approx(peak / 2)
        assert lr(2000) == pytest.approx(peak)
        assert lr(21000) == pytest.approx((peak + minimum) / 2)
        assert lr(40000) == pytest.approx(minimum)
        decay = [lr(step) for step in range(2000, 40001, 1000)]
        assert all(a >= b for a, b in zip(decay, decay[1:]))
        assert all(value >= minimum for value in decay)


def test_scheduler_arguments_persist_in_native_config_artifacts(tmp_path):
    config = build_config(Options(min_learning_rate=5e-7))
    config.validate()
    directory = tmp_path / "experiment_cfg"
    save_run_config_artifacts(directory, tmp_path, config, "lr-check")
    for name in ("config.yaml", "conf.yaml"):
        saved = yaml.safe_load((directory / name).read_text())["training"]
        assert saved["lr_scheduler_type"] == "cosine_with_min_lr"
        assert saved["lr_scheduler_kwargs"] == {"min_lr": 5e-7}
    assert TrainingConfig().lr_scheduler_type == "cosine"


@pytest.mark.parametrize("minimum", [-1e-7, 2e-4, float("nan"), float("inf")])
def test_invalid_minimum_rejected(minimum):
    with pytest.raises(ValueError, match="min_learning_rate"):
        Options(learning_rate=1e-4, min_learning_rate=minimum)
