from copy import deepcopy

from gr00t.data.dataset.sharded_single_step_dataset import extract_step_data
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.policy.gr00t_policy import Gr00tSimPolicyWrapper
from gr00t_flow2act.client import MemoryClientPolicy
from gr00t_flow2act.data import SUITES, TemporalDataset
from gr00t_flow2act.launch_finetune import REPO, Options, build_config
from gr00t_flow2act.model import Gr00tFlow2Act
from gr00t_flow2act.policy import Flow2ActPolicy
from gr00t_flow2act.processing import TemporalProcessor
from gr00t_flow2act.tests.conftest import tiny_config
import numpy as np
import pytest
import torch
from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration


def test_real_processor_checkpoint_policy_needs_no_teacher_or_motion_cache(monkeypatch, tmp_path):
    base = REPO / "checkpoints/GR00T-N1.7-3B"
    vlm = REPO / "checkpoints/Cosmos-Reason2-2B"
    if not (base / "processor_config.json").exists():
        pytest.skip("Pretrained processor is unavailable")
    torch.set_num_threads(2)
    # Keep the real tokenizer IDs and patch geometry; shrink only trainable dimensions/depth.
    qwen = Qwen3VLConfig.from_pretrained(vlm, local_files_only=True)
    for key, value in dict(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        rope_scaling={"rope_type": "default", "mrope_section": [2, 1, 1]},
    ).items():
        setattr(qwen.text_config, key, value)
    for key, value in dict(
        depth=2,
        hidden_size=32,
        intermediate_size=64,
        num_heads=4,
        out_hidden_size=64,
        deepstack_visual_indexes=[0, 1],
    ).items():
        setattr(qwen.vision_config, key, value)
    qwen._attn_implementation = "eager"
    monkeypatch.setattr(
        "gr00t.model.modules.qwen3_backbone.Qwen3VLForConditionalGeneration.from_pretrained",
        lambda *args, **kwargs: Qwen3VLForConditionalGeneration(deepcopy(qwen)),
    )
    config = tiny_config(
        model_name=str(vlm),
        max_state_dim=132,
        max_action_dim=132,
        max_num_embodiments=32,
        action_horizon=40,
        supervised_action_horizon=16,
        future_horizon=10,
        execute_horizon=10,
        teacher_weights_dir="/missing-da3",
        motion_cache_root="/missing-motion-cache",
    )
    model = Gr00tFlow2Act(config)
    model.save_pretrained(tmp_path)
    modalities = build_config(Options()).data.modality_configs
    processor = TemporalProcessor.from_pretrained(
        base,
        model_name=str(vlm),
        modality_configs=modalities,
        use_relative_action=True,
        transformers_loading_kwargs={"local_files_only": True},
    )
    dataset = TemporalDataset(
        dataset_path=REPO / "data/libero_lerobot" / SUITES[0],
        embodiment_tag=EmbodimentTag.LIBERO_PANDA,
        modality_configs=modalities["libero_sim"],
        stage_config=tiny_config("baseline").stage_config(),
    )
    processor.set_statistics({"libero_sim": dataset.get_dataset_statistics()})
    processor.save_pretrained(tmp_path / "processor")

    def forbidden(*args, **kwargs):
        raise AssertionError("Inference attempted to load training supervision")

    monkeypatch.setattr("gr00t_flow2act.teacher.FrozenDA3Teacher.__init__", forbidden)
    monkeypatch.setattr("gr00t_flow2act.cache.MotionCacheFlow2Act.__init__", forbidden)
    native = Flow2ActPolicy(tmp_path, device="cpu")
    client = MemoryClientPolicy(Gr00tSimPolicyWrapper(native), native.metadata())
    episode = dataset.episode_loader[0]
    for step in (0, 10, 20):
        data = extract_step_data(
            episode, step, modalities["libero_sim"], EmbodimentTag.LIBERO_PANDA, True
        )
        observation = {
            f"video.{key}": np.asarray(value)[None] for key, value in data.images.items()
        }
        observation.update(
            {f"state.{key}": value.astype(np.float32)[None] for key, value in data.states.items()}
        )
        observation[modalities["libero_sim"]["language"].modality_keys[0]] = [data.text]
        action, _ = client.get_action(observation)
        for value in action.values():
            assert value.shape[:2] == (1, 16)
            assert value.dtype == np.float32 and np.isfinite(value).all()
        client.advance([False], [False], {"n_env_steps": [10]})
