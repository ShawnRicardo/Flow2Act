import os
import subprocess

from gr00t_flow2act.launch_finetune import REPO, Options, build_config
import pytest


@pytest.mark.parametrize(
    "gbs,ga,gpus,per_device",
    [(256, 1, 8, 32), (256, 4, 8, 8), (256, 8, 8, 4), (256, 2, 16, 8)],
)
def test_effective_batch_maps_to_native_trainer(gbs, ga, gpus, per_device):
    config = build_config(
        Options(global_batch_size=gbs, gradient_accumulation_steps=ga, num_gpus=gpus)
    )
    training = config.training
    assert training.global_batch_size == per_device * gpus
    assert training.global_batch_size // training.num_gpus == per_device
    assert training.gradient_accumulation_steps == ga
    assert training.accumulated_batch_size == gbs


@pytest.mark.parametrize(
    "gbs,ga,gpus", [(0, 1, 8), (256, 0, 8), (256, 1, 0), (256, 3, 8), (8, 2, 8)]
)
def test_invalid_effective_batch_rejected(gbs, ga, gpus):
    with pytest.raises(ValueError):
        Options(global_batch_size=gbs, gradient_accumulation_steps=ga, num_gpus=gpus)


@pytest.mark.parametrize(
    "gbs,ga,valid",
    [(256, 1, True), (256, 4, True), (256, 3, False), (8, 2, False), (256, 0, False)],
)
def test_shell_batch_validation_and_report(gbs, ga, valid):
    script = (REPO / "train_scripts/train_flow2act_libero.sh").read_text()
    validation = script[script.index("WORLD_SIZE=$((") : script.index("if (( NNODES > 1 ))")]
    report = next(line for line in script.splitlines() if line.startswith('echo "world='))
    env = dict(
        os.environ,
        NNODES="1",
        NPROC_PER_NODE="8",
        NODE_RANK="0",
        MASTER_ADDR="127.0.0.1",
        GLOBAL_BATCH_SIZE=str(gbs),
        GRADIENT_ACCUMULATION_STEPS=str(ga),
    )
    result = subprocess.run(
        ["bash", "-eu", "-c", validation + report], env=env, capture_output=True, text=True
    )
    if valid:
        assert result.returncode == 0, result.stderr
        assert f"per-device batch={gbs // ga // 8}," in result.stdout
        assert f"global forward batch={gbs // ga}," in result.stdout
        assert f"effective optimizer batch={gbs}" in result.stdout
    else:
        assert result.returncode == 2
        assert "divisible by WORLD_SIZE * GRADIENT_ACCUMULATION_STEPS" in result.stderr


def test_public_training_cli_uses_fixed_objective(capsys):
    import tyro

    assert tyro.cli(Options, args=[]).stage == "motion3d"
    with pytest.raises(SystemExit) as error:
        tyro.cli(Options, args=["--stage", "baseline"])
    assert error.value.code != 0
