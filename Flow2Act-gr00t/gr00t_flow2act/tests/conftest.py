from copy import deepcopy

from gr00t_flow2act.config import Gr00tFlow2ActConfig
from gr00t_flow2act.model import Gr00tFlow2Act
import pytest
import torch
from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration


@pytest.fixture
def local_tiny_backbone(monkeypatch):
    torch.set_num_threads(2)
    config = Qwen3VLConfig(
        text_config=dict(
            vocab_size=64,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            rope_scaling={"rope_type": "default", "mrope_section": [2, 1, 1]},
            pad_token_id=0,
        ),
        vision_config=dict(
            depth=2,
            hidden_size=32,
            intermediate_size=64,
            num_heads=4,
            out_hidden_size=64,
            patch_size=2,
            temporal_patch_size=2,
            spatial_merge_size=2,
            deepstack_visual_indexes=[0, 1],
            num_position_embeddings=16,
        ),
        image_token_id=5,
        video_token_id=6,
        vision_start_token_id=7,
        vision_end_token_id=8,
    )
    config._attn_implementation = "eager"
    monkeypatch.setattr(
        "gr00t.model.modules.qwen3_backbone.Qwen3VLForConditionalGeneration.from_pretrained",
        lambda *args, **kwargs: Qwen3VLForConditionalGeneration(deepcopy(config)),
    )
    monkeypatch.setattr(
        "gr00t.model.gr00t_n1d7.processing_gr00t_n1d7.Gr00tN1d7DataCollator.__init__",
        lambda *args, **kwargs: None,
    )


def tiny_config(stage="motion3d", memory_length=None, **kwargs):
    values = dict(
        stage=stage,
        memory_length=memory_length,
        select_layer=4,
        student_taps=(0, 1, 2, 3),
        supervised_action_horizon=3,
        execute_horizon=2,
        future_horizon=2,
        backbone_embedding_dim=64,
        hidden_size=64,
        input_embedding_dim=64,
        max_state_dim=8,
        max_action_dim=8,
        action_horizon=4,
        state_history_length=1,
        max_num_embodiments=4,
        max_seq_len=64,
        state_dropout_prob=0.0,
        use_flash_attention=False,
        load_bf16=False,
        backbone_trainable_params_fp32=False,
        tune_llm=True,
        tune_visual=True,
        teacher_dim=24,
        adapter_hidden_dim=16,
        motion_width=16,
        readout_hidden_dim=8,
        motion_grid_size=4,
        num_inference_timesteps=2,
        diffusion_model_cfg=dict(
            num_layers=2,
            num_attention_heads=2,
            attention_head_dim=32,
            norm_type="ada_norm",
            dropout=0.0,
            final_dropout=False,
            output_dim=64,
            interleave_self_attention=True,
            positional_embeddings=None,
        ),
    )
    values.update(kwargs)
    return Gr00tFlow2ActConfig(**values)


@pytest.fixture
def make_model(local_tiny_backbone):
    return lambda stage="motion3d", memory_length=None, **kwargs: Gr00tFlow2Act(
        tiny_config(stage, memory_length, **kwargs)
    )


def tiny_batch(config, batch_size=2):
    ids = torch.tensor([[9, 7, 5, 8, 7, 5, 8, 10, 11], [0, 9, 7, 5, 8, 7, 5, 8, 10]])[:batch_size]
    prefix = dict(
        input_ids=ids,
        attention_mask=(ids != 0).long(),
        image_grid_thw=torch.tensor([[1, 2, 2]] * batch_size * 2),
        pixel_values=torch.randn(batch_size * 2 * 4, 24),
    )
    result = {
        **prefix,
        "state": torch.randn(batch_size, 1, 8),
        "action": torch.randn(batch_size, 4, 8),
        "action_mask": torch.zeros(batch_size, 4, 8),
        "embodiment_id": torch.zeros(batch_size, dtype=torch.long),
    }
    result["action_mask"][:, :3, :7] = 1
    count = config.memory_length - 1
    result.update(
        history_inputs=[deepcopy(prefix) for _ in range(count)],
        history_state=torch.randn(batch_size, count, 8),
        history_valid=torch.ones(batch_size, count, dtype=torch.bool),
        history_ages=torch.arange(1, count + 1)[None].expand(batch_size, -1)
        * config.execute_horizon,
    )
    if config.stage_config().has_static:
        result["teacher_features"] = tuple(torch.randn(batch_size, 2, 2, 2, 24) for _ in range(4))
    if config.stage_config().has_motion:
        for dimensions, name in [(2, "2d"), (3, "3d")]:
            if name == "3d" and config.stage != "motion3d":
                continue
            result["motion_" + name] = torch.randn(batch_size, 2, dimensions, 4, 4).view(
                torch.int32
            )
            result["valid_" + name] = torch.ones(batch_size, 2, 4, 4, dtype=torch.bool)
    return result
