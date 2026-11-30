from copy import deepcopy
from types import SimpleNamespace

from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.model.gr00t_n1d7.image_augmentations import apply_with_replay
from gr00t.policy.server_client import MsgSerializer
from gr00t_flow2act.cache import MotionCacheFlow2Act
from gr00t_flow2act.client import MemoryClientPolicy
from gr00t_flow2act.data import SUITES, TemporalDataset
from gr00t_flow2act.launch_finetune import REPO, Options, build_config, validate_output
from gr00t_flow2act.losses import trajectory_loss
from gr00t_flow2act.policy import validate_history
from gr00t_flow2act.processing import TemporalProcessor
import numpy as np
from PIL import Image
import pytest
import torch


def test_config_defaults_and_output_safety(tmp_path):
    for stage, memory in [("baseline", 1), ("static", 1), ("motion2d", 3), ("motion3d", 3)]:
        config = build_config(Options(stage=stage))
        assert config.model.memory_length == memory
        assert config.model.select_layer == 16
        assert config.model.action_horizon == 40
        assert config.model.max_action_dim == 132
        assert config.data.seed == 42
        assert config.training.global_batch_size == 256
        assert config.training.max_steps == 30000
    (tmp_path / "existing-result").write_text("keep")
    with pytest.raises(FileExistsError):
        validate_output(tmp_path)
    validate_output(tmp_path, resume=True)
    for path in (REPO, REPO / "results", REPO / "results/train", REPO / "data/new-output"):
        with pytest.raises(ValueError, match="specific experiment"):
            validate_output(path, resume=True)
    alias = tmp_path / "alias"
    alias.symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError, match="specific experiment"):
        validate_output(alias, resume=True)


@pytest.mark.parametrize("suite", SUITES)
def test_real_cache_schema_and_validity(suite):
    root = REPO / "data/libero4mix_motion3d_flow2act"
    if not root.exists():
        pytest.skip("Real motion cache is not available")
    reader = MotionCacheFlow2Act(root, 10, True)
    canonical = suite.removesuffix("_no_noops_1.0.0_lerobot")
    sample = reader.load(canonical, 0, 0)
    assert sample["motion_2d"].shape == (10, 2, 32, 32)
    assert sample["motion_3d"].shape == (10, 3, 32, 32)
    assert (sample["valid_3d"] <= sample["valid_2d"]).all()
    assert np.isfinite(sample["motion_2d"]).all()
    assert (sample["motion_3d"] * (~sample["valid_3d"])[:, None] == 0).all()


def test_real_native_processor_history_and_fp32_labels():
    if not (REPO / "checkpoints/GR00T-N1.7-3B/processor_config.json").exists():
        pytest.skip("Pretrained processor is unavailable")
    config = build_config(Options(stage="motion3d"))
    processor = TemporalProcessor.from_pretrained(
        REPO / "checkpoints/GR00T-N1.7-3B",
        model_name=str(REPO / "checkpoints/Cosmos-Reason2-2B"),
        modality_configs=config.data.modality_configs,
        image_crop_size=[256, 256],
        image_target_size=[256, 256],
        shortest_image_edge=None,
        crop_fraction=None,
        random_rotation_angle=None,
        color_jitter_params={"brightness": 0.3, "contrast": 0.4, "saturation": 0.5, "hue": 0.08},
        use_relative_action=True,
        state_dropout_prob=0.2,
        transformers_loading_kwargs={"local_files_only": True},
    )
    dataset = TemporalDataset(
        dataset_path=REPO / "data/libero_lerobot" / SUITES[0],
        embodiment_tag=EmbodimentTag.LIBERO_PANDA,
        modality_configs=config.data.modality_configs["libero_sim"],
        stage_config=config.model.stage_config(),
        motion_cache_root=config.model.motion_cache_root,
    )
    assert processor.image_crop_size == processor.image_target_size == [256, 256]
    assert processor.shortest_image_edge is None and processor.crop_fraction is None
    assert processor.use_albumentations
    pixels = np.arange(256 * 256 * 3, dtype=np.uint8).reshape(256, 256, 3)
    transformed, _ = apply_with_replay(processor.eval_image_transform, [Image.fromarray(pixels)])
    np.testing.assert_array_equal(transformed[0].permute(1, 2, 0).numpy(), pixels)
    shared, _ = apply_with_replay(
        processor.train_image_transform, [Image.fromarray(pixels) for _ in range(6)]
    )
    for image in shared[1:]:
        torch.testing.assert_close(image, shared[0], atol=0, rtol=0)
    processor.set_statistics({"libero_sim": dataset.get_dataset_statistics()})
    dataset.set_processor(processor)
    episode = dataset.episode_loader[0]
    samples = [dataset.temporal_datapoint(episode, step, 0) for step in (0, 10, 20)]
    assert [s["history_valid"].tolist() for s in samples] == [
        [False, False],
        [True, False],
        [True, True],
    ]
    assert np.count_nonzero(samples[0]["history_state"]) == 0
    assert samples[2]["history_ages"].tolist() == [10, 20]
    batch = processor.collator(samples)["inputs"]
    assert batch["action"].shape == (3, 40, 132)
    assert batch["action_mask"][:, 16:].sum() == 0
    assert len(batch["history_inputs"]) == 2
    assert batch["motion_2d"].dtype == torch.int32
    np.testing.assert_array_equal(
        batch["motion_2d"].view(torch.float32).numpy(), np.stack([s["motion_2d"] for s in samples])
    )
    # A control-step image cannot accidentally become an extra VLM input.
    assert batch["image_grid_thw"].shape == (6, 3)
    assert batch["history_inputs"][0]["image_grid_thw"].shape == (6, 3)


def test_masked_trajectory_ignores_invalid_targets():
    prediction = torch.randn(1, 2, 2, 4, 4, requires_grad=True)
    target = torch.randn_like(prediction)
    valid = torch.zeros(1, 2, 4, 4, dtype=torch.bool)
    loss = trajectory_loss(prediction, target, valid, beta=1 / 256)
    assert loss == 0
    loss.backward()
    assert prediction.grad.abs().sum() == 0


class RecordingPolicy:
    def __init__(self):
        self.requests = []
        self.fail_next = False

    def reset(self, options=None):
        return {}

    def get_action(self, observation, options=None):
        if self.fail_next:
            self.fail_next = False
            raise RuntimeError("RPC timeout")
        # Exercise the actual RPC serializer on nested numpy history payloads.
        self.requests.append(MsgSerializer.from_bytes(MsgSerializer.to_bytes(options)))
        return {"action": np.zeros((2, 16, 7), np.float32)}, {}


def test_client_fifo_episode_isolation_and_retries():
    remote = RecordingPolicy()
    client = MemoryClientPolicy(remote, {"memory_length": 3, "execute_horizon": 10})
    obs = {"video.image": np.zeros((2, 1, 2, 2, 3), np.uint8)}
    client.get_action(obs)
    client.get_action(obs)  # Same decision retried: no duplicate history entry.
    client.advance([False, False], [False, False], {"n_env_steps": [10, 10]})
    remote.fail_next = True
    with pytest.raises(RuntimeError):
        client.get_action(obs)
    client.get_action(obs)
    assert [r["decision_step"] for r in remote.requests[-1]["decisions"][0]["history"]] == [0]
    client.advance([True, False], [False, False], {"n_env_steps": [3, 10]})
    client.get_action(obs)
    decisions = remote.requests[-1]["decisions"]
    assert decisions[0]["history"] == []
    assert decisions[0]["episode_id"] != decisions[1]["episode_id"]
    assert [r["decision_step"] for r in decisions[1]["history"]] == [10, 0]
    config = SimpleNamespace(memory_length=3, execute_horizon=10)
    for decision in decisions:
        validate_history(decision, config)
    wrong = deepcopy(decisions[1])
    wrong["history"][0]["episode_id"] += 1
    with pytest.raises(ValueError, match="environment or episode"):
        validate_history(wrong, config)
