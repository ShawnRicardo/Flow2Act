"""Add episode-local decision history and read-only motion labels to native shards."""

from gr00t.data.dataset.sharded_single_step_dataset import (
    ShardedSingleStepDataset,
    extract_step_data,
)
import numpy as np

from .cache import MotionCacheFlow2Act


SUITES = (
    "libero_10_no_noops_1.0.0_lerobot",
    "libero_goal_no_noops_1.0.0_lerobot",
    "libero_object_no_noops_1.0.0_lerobot",
    "libero_spatial_no_noops_1.0.0_lerobot",
)


class TemporalDataset(ShardedSingleStepDataset):
    def __init__(self, *args, stage_config, motion_cache_root=None, **kwargs):
        self.stage_config = stage_config
        super().__init__(*args, **kwargs)
        from pathlib import Path

        name = Path(self.dataset_path).name
        if name not in SUITES:
            raise ValueError(f"Expected one of the four LIBERO suites, got {name}")
        self.suite = name.removesuffix("_no_noops_1.0.0_lerobot")
        self.motion_cache = (
            MotionCacheFlow2Act(
                motion_cache_root, stage_config.future_horizon, stage_config.has_3d
            )
            if stage_config.has_motion
            else None
        )

    def temporal_datapoint(self, episode, step, episode_index):
        cfg = self.stage_config
        current = extract_step_data(
            episode, step, self.modality_configs, self.embodiment_tag, self.allow_padding
        )
        valid = [step >= offset for offset in cfg.history_offsets]
        contents = [current]
        for offset, keep in zip(cfg.history_offsets, valid, strict=True):
            contents.append(
                extract_step_data(
                    episode,
                    step - offset,
                    self.modality_configs,
                    self.embodiment_tag,
                    self.allow_padding,
                )
                if keep
                else current
            )
        result = self.processor.process_sequence(contents, valid, list(cfg.history_offsets))
        if cfg.has_static:
            result["teacher_images"] = np.stack(
                [
                    np.asarray(current.images[view][0], dtype=np.uint8).transpose(2, 0, 1)
                    for view in self.modality_configs["video"].modality_keys
                ]
            )
        if self.motion_cache is not None:
            result.update(self.motion_cache.load(self.suite, episode_index, step))
        return result

    def get_shard(self, idx):
        datapoints = []
        for ep_idx, steps in self.sharded_episodes[idx]:
            episode = self.episode_loader[ep_idx]
            episode_index = self.episode_loader.episodes_metadata[ep_idx]["episode_index"]
            for step in steps:
                datapoints.append(self.temporal_datapoint(episode, int(step), episode_index))
        return datapoints
