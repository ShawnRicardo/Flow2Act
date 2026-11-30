from copy import deepcopy
import json

from gr00t.model.gr00t_n1d7.gr00t_n1d7 import Gr00tN1d7
from gr00t_flow2act.backbone import action_context, encode, image_grids
from gr00t_flow2act.checkpoint import load_policy
from gr00t_flow2act.tests.conftest import tiny_batch
import pytest
from safetensors.torch import load_file, save_file
import torch


@pytest.mark.parametrize("stage", ["baseline", "static", "motion2d", "motion3d"])
def test_all_stages_forward_backward_generate(make_model, stage):
    model = make_model(stage)
    batch = tiny_batch(model.config)
    result = model(batch)
    assert torch.isfinite(result["loss"])
    result["loss"].backward()
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            assert parameter.grad is not None, name
            assert torch.isfinite(parameter.grad).all(), name
    if model.geo_motion.config.has_motion:
        assert model.geo_motion.future_queries.grad.abs().sum() > 0
        assert model.geo_motion.memory_projection.weight.grad.abs().sum() > 0
    model.eval()
    inference = {k: v for k, v in batch.items() if k != "action"}
    generated = model.get_action(inference)["action_pred"]
    assert generated.shape == (2, 4, 8)
    assert torch.isfinite(generated).all()


def test_baseline_exact_native_parity(make_model):
    variant = make_model("baseline")
    native = Gr00tN1d7(variant.config)
    native.load_state_dict(variant.state_dict(), strict=True)
    batch = tiny_batch(variant.config)
    variant.eval()
    native.eval()
    torch.manual_seed(71)
    expected = native(deepcopy(batch))
    torch.manual_seed(71)
    actual = variant(deepcopy(batch))
    torch.testing.assert_close(actual["loss"], expected["loss"], atol=0, rtol=0)
    torch.manual_seed(8)
    inference = {k: v for k, v in batch.items() if k != "action"}
    expected = native.get_action(deepcopy(inference))["action_pred"]
    torch.manual_seed(8)
    actual = variant.get_action(deepcopy(inference))["action_pred"]
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_suffix_prefix_positions_and_action_filter(make_model):
    model = make_model().eval()
    batch = tiny_batch(model.config)
    suffix, mask = model._history_suffix(batch, batch["state"])
    original = encode(model.backbone, batch, taps=model.config.student_taps)
    encoded = encode(
        model.backbone, batch, taps=model.config.student_taps, suffix=suffix, suffix_mask=mask
    )
    current_mask = batch["attention_mask"].bool()
    torch.testing.assert_close(
        original.backbone_features[current_mask],
        encoded.backbone_features[:, :9][current_mask],
        atol=2e-6,
        rtol=2e-6,
    )
    for plain, augmented in zip(original.tap_hidden, encoded.tap_hidden):
        torch.testing.assert_close(
            image_grids(model.backbone, batch, plain),
            image_grids(model.backbone, batch, augmented),
            atol=2e-6,
            rtol=2e-6,
        )
    context = action_context(encoded, model.config.future_horizon)
    assert context.backbone_features.shape[1] == 9 + 2
    assert not context.image_mask[:, -2:].any()
    # Masked missing history must not shift future rotary positions.
    missing = deepcopy(batch)
    missing["history_valid"].zero_()
    missing["history_ages"].zero_()
    suffix, mask = model._history_suffix(missing, missing["state"])
    start = encode(model.backbone, missing, suffix=suffix, suffix_mask=mask)
    assert start.position_ids[0, 0, -1] == original.backbone_attention_mask[0].sum() + 2


def test_queries_observe_history_and_do_not_backprop_through_history(make_model):
    model = make_model().eval()
    batch = tiny_batch(model.config)
    batch["history_inputs"][0]["pixel_values"].requires_grad_()
    _, _, encoded, _ = model._encode_inputs(batch, training=False)
    queries = encoded.backbone_features[:, -2:]
    altered = deepcopy(batch)
    altered["history_inputs"][0]["pixel_values"] = torch.randn_like(batch["pixel_values"]) * 4
    _, _, changed, _ = model._encode_inputs(altered, training=False)
    assert not torch.allclose(queries, changed.backbone_features[:, -2:])
    queries.square().mean().backward()
    assert batch["history_inputs"][0]["pixel_values"].grad is None
    assert model.geo_motion.memory_projection.weight.grad.abs().sum() > 0


def test_checkpoint_roundtrip_and_strict_shape(make_model, tmp_path):
    model = make_model()
    model.save_pretrained(tmp_path)
    reloaded = load_policy(tmp_path)
    assert reloaded.config.memory_length == 3
    assert reloaded.config.stage == "motion3d"
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, reloaded.state_dict()[key], atol=0, rtol=0)
    assert not any("teacher" in key for key in model.state_dict())
    wrong = deepcopy(model.config)
    wrong.future_horizon = 3
    with pytest.raises(ValueError, match="future_horizon"):
        load_policy(tmp_path, wrong)


def test_checkpointing_preserves_auxiliary_gradients(make_model):
    model = make_model("static")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model(tiny_batch(model.config))["loss"].backward()
    assert model.geo_motion.shared_adapter.output_projection.weight.grad.abs().sum() > 0


def test_base_initialization_rejects_missing_native_weight(make_model, tmp_path):
    base = make_model("baseline")
    base.save_pretrained(tmp_path)
    config_path = tmp_path / "config.json"
    values = json.loads(config_path.read_text())
    values["model_type"] = "Gr00tN1d7"
    config_path.write_text(json.dumps(values))
    requested = make_model("motion3d").config
    initialized = load_policy(tmp_path, requested)
    assert initialized.geo_motion.future_queries.shape == (2, 64)
    state = load_file(tmp_path / "model.safetensors")
    missing = next(
        key for key in state if key.startswith("action_head.") and key.endswith("weight")
    )
    del state[missing]
    save_file(state, tmp_path / "model.safetensors", metadata={"format": "pt"})
    with pytest.raises(RuntimeError, match="Checkpoint mismatch"):
        load_policy(tmp_path, requested)


def test_amp_history_preserves_current_backbone_gradients(make_model):
    model = make_model()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss = model(tiny_batch(model.config))["loss"]
    loss.backward()
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            assert parameter.grad is not None, name
            assert torch.isfinite(parameter.grad).all(), name
