"""Verify the public cache names against the actual episode reader."""

import json

from gr00t_flow2act.cache import FILES_FLOW2ACT, SCHEMA_FLOW2ACT, MotionCacheFlow2Act
import numpy as np
import pytest


def test_flow2act_named_motion_cache(tmp_path):
    metadata = {
        "schema": SCHEMA_FLOW2ACT,
        "coordinate": "displacement_xy_div_wh",
        "source_camera": "observation.images.image",
        "image_hw": [256, 256],
        "grid_hw": [32, 32],
        "horizon": 2,
        "has_motion_3d": True,
        "raw_xyz_flow_used": False,
        "optional_3d": "native_UV_plus_original_DA3_depth_fullK_C2W_in_current_camera_div_anchor_median_depth",
    }
    header = tmp_path / "metadata_flow2act.json"
    header.write_text(json.dumps(metadata))
    episode = tmp_path / "libero_10/episode_000000"
    episode.mkdir(parents=True)
    arrays = {
        "motion_2d": np.full((1, 2, 2, 32, 32), 0.125, np.float32),
        "visconf": np.ones((1, 2, 2, 32, 32), np.float32),
        "in_bounds": np.ones((1, 2, 32, 32), bool),
        "horizon_valid": np.ones((1, 2), bool),
        "motion_3d": np.full((1, 2, 3, 32, 32), 0.25, np.float32),
        "valid_3d": np.ones((1, 2, 32, 32), bool),
    }
    for key, array in arrays.items():
        np.save(episode / FILES_FLOW2ACT[key], array)
    sample = MotionCacheFlow2Act(tmp_path, 2, True).load("10", 0, 0)
    np.testing.assert_array_equal(sample["motion_2d"], arrays["motion_2d"][0])
    np.testing.assert_array_equal(sample["motion_3d"], arrays["motion_3d"][0])
    assert sample["valid_2d"].all() and sample["valid_3d"].all()
    metadata["coordinate"] = "unsupported"
    header.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="normalized current-anchor displacement"):
        MotionCacheFlow2Act(tmp_path, 2, True)
