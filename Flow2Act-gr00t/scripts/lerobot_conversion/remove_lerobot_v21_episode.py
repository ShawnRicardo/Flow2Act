#!/usr/bin/env python3

"""Remove one episode from a LeRobot v2.1 dataset and reindex it safely.

The corrected dataset is built and validated in a sibling staging directory.
Only after that succeeds is the original dataset moved to an explicit recovery
path and the corrected dataset atomically published at the original path.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
from typing import Any
import uuid

import pyarrow as pa
import pyarrow.parquet as pq


META_FILENAMES = {"episodes.jsonl", "episodes_stats.jsonl", "info.json", "tasks.jsonl"}


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        value = json.load(file)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as file:
        values = [json.loads(line) for line in file if line.strip()]
    if not all(isinstance(value, dict) for value in values):
        raise ValueError(f"Expected JSON objects in {path}")
    return values


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    path.chmod(0o777)


def write_jsonl(path: Path, values: list[dict[str, Any]]) -> None:
    text = "".join(json.dumps(value, ensure_ascii=False) + "\n" for value in values)
    path.write_text(text, encoding="utf-8")
    path.chmod(0o777)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def format_path(
    dataset: Path,
    pattern: str,
    episode_index: int,
    chunks_size: int,
    *,
    video_key: str = "",
) -> Path:
    return dataset / pattern.format(
        episode_chunk=episode_index // chunks_size,
        episode_index=episode_index,
        video_key=video_key,
    )


def scalar_stats(values: list[int]) -> dict[str, list[int | float]]:
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / len(values)
    return {
        "min": [min(values)],
        "max": [max(values)],
        "mean": [mean],
        "std": [math.sqrt(variance)],
        "count": [len(values)],
    }


def replace_int_column(table: pa.Table, name: str, values: list[int]) -> pa.Table:
    index = table.schema.get_field_index(name)
    if index < 0:
        raise ValueError(f"Required parquet column is missing: {name}")
    field = table.schema.field(index)
    return table.set_column(index, field, pa.array(values, type=field.type))


def video_keys(info: dict[str, Any]) -> list[str]:
    return sorted(
        key
        for key, feature in info["features"].items()
        if isinstance(feature, dict) and feature.get("dtype") == "video"
    )


def remove_episode(dataset: Path, episode_to_remove: int, recovery_path: Path) -> None:
    if dataset.is_symlink() or not dataset.is_dir():
        raise ValueError(f"Dataset must be a real directory: {dataset}")
    if recovery_path.exists() or recovery_path.is_symlink():
        raise FileExistsError(f"Recovery path already exists: {recovery_path}")
    if recovery_path == dataset or recovery_path.is_relative_to(dataset):
        raise ValueError("Recovery path must be outside the dataset")

    meta = dataset / "meta"
    meta_files = {path.name for path in meta.iterdir() if path.is_file()}
    if meta_files != META_FILENAMES:
        raise ValueError(
            f"Unsupported metadata set in {meta}; expected={sorted(META_FILENAMES)}, "
            f"found={sorted(meta_files)}"
        )
    image_files = [path for path in (dataset / "images").rglob("*") if path.is_file()]
    if image_files:
        raise ValueError("Datasets with standalone image files are not supported")

    info = read_json(meta / "info.json")
    tasks = read_jsonl(meta / "tasks.jsonl")
    episodes = read_jsonl(meta / "episodes.jsonl")
    episode_stats = read_jsonl(meta / "episodes_stats.jsonl")
    total_episodes = int(info["total_episodes"])
    if not 0 <= episode_to_remove < total_episodes:
        raise IndexError(f"episode_index must be in [0, {total_episodes})")
    expected_ids = list(range(total_episodes))
    if [int(record["episode_index"]) for record in episodes] != expected_ids:
        raise ValueError("episodes.jsonl is not contiguous and ordered")
    if [int(record["episode_index"]) for record in episode_stats] != expected_ids:
        raise ValueError("episodes_stats.jsonl is not contiguous and ordered")
    if len(episodes) != total_episodes or len(episode_stats) != total_episodes:
        raise ValueError("Metadata episode counts do not match info.json")

    chunks_size = int(info["chunks_size"])
    data_pattern = str(info["data_path"])
    video_pattern = str(info["video_path"])
    cameras = video_keys(info)
    staging = dataset.parent / f".{dataset.name}.rewrite-incomplete-{uuid.uuid4().hex}"
    staging.mkdir(mode=0o777)
    (staging / "meta").mkdir(mode=0o777)
    for image_dir in [dataset / "images", *(dataset / "images").rglob("*")]:
        if image_dir.is_dir():
            relative = image_dir.relative_to(dataset)
            (staging / relative).mkdir(mode=0o777, parents=True, exist_ok=True)

    source_frame = 0
    new_frame = 0
    new_episode = 0
    rewritten_episodes: list[dict[str, Any]] = []
    rewritten_episode_stats: list[dict[str, Any]] = []
    removed_assets: dict[str, Any] | None = None

    for old_episode, (episode, stats_record) in enumerate(
        zip(episodes, episode_stats, strict=True)
    ):
        source_parquet = format_path(dataset, data_pattern, old_episode, chunks_size)
        if not source_parquet.is_file():
            raise FileNotFoundError(source_parquet)
        table = pq.read_table(source_parquet)
        length = int(episode["length"])
        if table.num_rows != length:
            raise ValueError(f"Length mismatch for {source_parquet}")
        if table["frame_index"].to_pylist() != list(range(length)):
            raise ValueError(f"frame_index mismatch in {source_parquet}")
        if table["episode_index"].to_pylist() != [old_episode] * length:
            raise ValueError(f"episode_index mismatch in {source_parquet}")
        if table["index"].to_pylist() != list(range(source_frame, source_frame + length)):
            raise ValueError(f"Global index mismatch in {source_parquet}")

        source_videos = [
            format_path(
                dataset,
                video_pattern,
                old_episode,
                chunks_size,
                video_key=camera,
            )
            for camera in cameras
        ]
        if not all(path.is_file() for path in source_videos):
            missing = [str(path) for path in source_videos if not path.is_file()]
            raise FileNotFoundError(f"Missing video assets: {missing}")

        if old_episode == episode_to_remove:
            removed_assets = {
                "old_episode_index": old_episode,
                "length": length,
                "tasks": episode.get("tasks", []),
                "parquet": str(source_parquet.relative_to(dataset)),
                "parquet_sha256": sha256(source_parquet),
                "videos": [
                    {
                        "path": str(path.relative_to(dataset)),
                        "sha256": sha256(path),
                    }
                    for path in source_videos
                ],
            }
            source_frame += length
            continue

        new_indices = list(range(new_frame, new_frame + length))
        task_indices = [int(value) for value in table["task_index"].to_pylist()]
        table = replace_int_column(table, "episode_index", [new_episode] * length)
        table = replace_int_column(table, "index", new_indices)
        destination_parquet = format_path(staging, data_pattern, new_episode, chunks_size)
        destination_parquet.parent.mkdir(mode=0o777, parents=True, exist_ok=True)
        pq.write_table(table, destination_parquet, compression="snappy")
        destination_parquet.chmod(0o777)

        for camera, source_video in zip(cameras, source_videos, strict=True):
            destination_video = format_path(
                staging,
                video_pattern,
                new_episode,
                chunks_size,
                video_key=camera,
            )
            destination_video.parent.mkdir(mode=0o777, parents=True, exist_ok=True)
            shutil.copy2(source_video, destination_video)
            destination_video.chmod(0o777)

        new_episode_record = dict(episode)
        new_episode_record["episode_index"] = new_episode
        rewritten_episodes.append(new_episode_record)
        new_stats_record = dict(stats_record)
        new_stats_record["episode_index"] = new_episode
        stats = dict(new_stats_record["stats"])
        stats["episode_index"] = scalar_stats([new_episode] * length)
        stats["index"] = scalar_stats(new_indices)
        stats["task_index"] = scalar_stats(task_indices)
        new_stats_record["stats"] = stats
        rewritten_episode_stats.append(new_stats_record)

        source_frame += length
        new_frame += length
        new_episode += 1

    if removed_assets is None:
        raise RuntimeError("The requested episode was not encountered")
    if source_frame != int(info["total_frames"]):
        raise ValueError("Source frame total does not match info.json")

    updated_info = dict(info)
    updated_info["total_episodes"] = new_episode
    updated_info["total_frames"] = new_frame
    updated_info["total_videos"] = new_episode * len(cameras)
    updated_info["total_chunks"] = math.ceil(new_episode / chunks_size)
    updated_info["splits"] = {"train": f"0:{new_episode}"}
    write_json(staging / "meta" / "info.json", updated_info)
    write_jsonl(staging / "meta" / "tasks.jsonl", tasks)
    write_jsonl(staging / "meta" / "episodes.jsonl", rewritten_episodes)
    write_jsonl(staging / "meta" / "episodes_stats.jsonl", rewritten_episode_stats)
    write_json(
        staging / "meta" / "removal_manifest.json",
        {
            "format": "lerobot-v2.1-removal-manifest-v1",
            "source_dataset": str(dataset),
            "source_metadata_sha256": {
                name: sha256(meta / name) for name in sorted(META_FILENAMES)
            },
            "removed": removed_assets,
            "old_total_episodes": total_episodes,
            "new_total_episodes": new_episode,
            "old_total_frames": int(info["total_frames"]),
            "new_total_frames": new_frame,
            "recovery_path": str(recovery_path),
        },
    )

    expected_files = new_episode * (1 + len(cameras)) + len(META_FILENAMES) + 1
    actual_files = len([path for path in staging.rglob("*") if path.is_file()])
    if actual_files != expected_files:
        raise RuntimeError(
            f"Output file count mismatch: expected={expected_files}, got={actual_files}"
        )
    for path in [staging, *staging.rglob("*")]:
        path.chmod(0o777)

    recovery_path.parent.mkdir(mode=0o777, parents=True, exist_ok=True)
    dataset.rename(recovery_path)
    try:
        staging.rename(dataset)
    except BaseException:
        recovery_path.rename(dataset)
        raise

    print(
        json.dumps(
            {
                "dataset": str(dataset),
                "recovery_path": str(recovery_path),
                "removed_episode_index": episode_to_remove,
                "removed_frames": int(removed_assets["length"]),
                "total_episodes": new_episode,
                "total_frames": new_frame,
                "total_videos": new_episode * len(cameras),
            },
            indent=2,
        )
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--episode-index", required=True, type=int)
    parser.add_argument("--recovery-path", required=True, type=Path)
    return parser.parse_args()


def main() -> None:
    os.umask(0)
    args = parse_args()
    dataset = args.dataset.expanduser().resolve(strict=True)
    recovery_path = args.recovery_path.expanduser().resolve(strict=False)
    remove_episode(dataset, args.episode_index, recovery_path)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"episode removal failed: {error}", file=sys.stderr)
        raise
