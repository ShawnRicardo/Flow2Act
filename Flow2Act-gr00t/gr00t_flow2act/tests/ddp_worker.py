"""Two-rank CUDA smoke of the real tiny Qwen/DiT graph; no production weights."""

from copy import deepcopy
import json
import os
from unittest.mock import patch

from gr00t_flow2act.model import Gr00tFlow2Act
from gr00t_flow2act.tests.conftest import tiny_batch, tiny_config
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration


def main():
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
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
    config._attn_implementation = "sdpa"
    with (
        patch(
            "gr00t.model.modules.qwen3_backbone.Qwen3VLForConditionalGeneration.from_pretrained",
            lambda *a, **kw: Qwen3VLForConditionalGeneration(deepcopy(config)),
        ),
        patch(
            "gr00t.model.gr00t_n1d7.processing_gr00t_n1d7.Gr00tN1d7DataCollator.__init__",
            lambda *a, **kw: None,
        ),
    ):
        model = Gr00tFlow2Act(tiny_config("motion3d")).cuda(rank)
    wrapped = DistributedDataParallel(model, device_ids=[rank], find_unused_parameters=False)
    optimizer = torch.optim.SGD(wrapped.parameters(), lr=1e-3)
    for _ in range(2):
        batch = tiny_batch(model.config, batch_size=1)
        batch["teacher_features"] = tuple(x.cuda(rank) for x in batch["teacher_features"])
        optimizer.zero_grad()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            result = wrapped(batch)
        result["loss"].backward()
        for name, parameter in model.named_parameters():
            if parameter.requires_grad:
                assert parameter.grad is not None, name
                assert torch.isfinite(parameter.grad).all(), name
        optimizer.step()
    value = result["loss"].detach().float()
    dist.all_reduce(value)
    if dist.get_rank() == 0:
        print(
            json.dumps(
                {
                    "world_size": 2,
                    "per_device_batch": 1,
                    "global_batch_size": 2,
                    "gradient_accumulation_steps": 1,
                    "optimizer_updates": 2,
                    "mean_final_loss": value.item() / 2,
                }
            ),
            flush=True,
        )
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
