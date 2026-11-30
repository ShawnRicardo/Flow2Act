#!/usr/bin/env python3

"""Merge compatible LeRobot v2.1 datasets without mixing episode assets.

Each input episode is assigned a new global episode index. Its parquet file and
all videos are moved through the same explicit old-to-new mapping, while frame
indices, global sample indices, task indices, and metadata are rewritten.
Sources are never modified and an existing output directory is never replaced.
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


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        value = json.load(file)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as file:
        records = [json.loads(line) for line in file if line.strip()]
    if not all(isinstance(record, dict) for record in records):
        raise ValueError(f"Expected JSON objects in {path}")
    return records


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    path.chmod(0o777)


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    text = "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records)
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
    count = len(values)
    mean = sum(values) / count
    variance = sum((value - mean) ** 2 for value in values) / count
    return {
        "min": [min(values)],
        "max": [max(values)],
        "mean": [mean],
        "std": [math.sqrt(variance)],
        "count": [count],
    }


def replace_int_column(table: pa.Table, name: str, values: list[int]) -> pa.Table:
    column_index = table.schema.get_field_index(name)
    if column_index < 0:
        raise ValueError(f"Required parquet column is missing: {name}")
    field = table.schema.field(column_index)
    return table.set_column(column_index, field, pa.array(values, type=field.type))


def video_keys(info: dict[str, Any]) -> list[str]:
    return sorted(
        key
        for key, feature in info["features"].items()
        if isinstance(feature, dict) and feature.get("dtype") == "video"
    )


def validate_contract(reference: dict[str, Any], candidate: dict[str, Any], source: Path) -> None:
    required_equal = (
        "codebase_version",
        "robot_type",
        "chunks_size",
        "fps",
        "data_path",
        "video_path",
        "features",
    )
    mismatches = [key for key in required_equal if candidate.get(key) != reference.get(key)]
    if mismatches:
        raise ValueError(f"Incompatible metadata in {source}; mismatched keys: {mismatches}")


def prepare_sources(source_paths: list[Path]) -> list[dict[str, Any]]:
    prepared: list[dict[str, Any]] = []
    reference_info: dict[str, Any] | None = None
    for source in source_paths:
        if source.is_symlink() or not source.is_dir():
            raise ValueError(f"Source must be a real directory: {source}")
        meta = source / "meta"
        info = read_json(meta / "info.json")
        episodes = read_jsonl(meta / "episodes.jsonl")
        tasks = read_jsonl(meta / "tasks.jsonl")
        episode_stats = read_jsonl(meta / "episodes_stats.jsonl")
        if reference_info is None:
            reference_info = info
        else:
            validate_contract(reference_info, info, source)
        expected_episodes = int(info["total_episodes"])
        if len(episodes) != expected_episodes or len(episode_stats) != expected_episodes:
            raise ValueError(
                f"Episode metadata count mismatch in {source}: info={expected_episodes}, "
                f"episodes={len(episodes)}, episode_stats={len(episode_stats)}"
            )
        episode_ids = [int(record["episode_index"]) for record in episodes]
        stats_ids = [int(record["episode_index"]) for record in episode_stats]
        expected_ids = list(range(expected_episodes))
        if episode_ids != expected_ids or stats_ids != expected_ids:
            raise ValueError(f"Episode indices are not contiguous and ordered in {source}")
        task_map = {int(record["task_index"]): str(record["task"]) for record in tasks}
        if len(task_map) != len(tasks):
            raise ValueError(f"Duplicate task_index values in {meta / 'tasks.jsonl'}")
        prepared.append(
            {
                "path": source,
                "info": info,
                "episodes": episodes,
                "tasks": tasks,
                "task_map": task_map,
                "episode_stats": episode_stats,
            }
        )
    return prepared


def merge(source_paths: list[Path], output: Path) -> None:
    sources = prepare_sources(source_paths)
    if not sources:
        raise ValueError("At least one source dataset is required")
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Refusing to replace existing output: {output}")
    output_parent = output.parent.resolve(strict=True)
    if output_parent in source_paths or any(
        output_parent.is_relative_to(path) for path in source_paths
    ):
        raise ValueError("Output must not be inside a source dataset")
    staging = output_parent / f".{output.name}.incomplete-{uuid.uuid4().hex}"
    staging.mkdir(mode=0o777)
    (staging / "meta").mkdir(mode=0o777)

    reference_info = sources[0]["info"]
    chunks_size = int(reference_info["chunks_size"])
    data_pattern = str(reference_info["data_path"])
    video_pattern = str(reference_info["video_path"])
    cameras = video_keys(reference_info)

    task_texts = list(
        dict.fromkeys(text for source in sources for text in source["task_map"].values())
    )
    global_task_map = {text: index for index, text in enumerate(task_texts)}
    merged_episodes: list[dict[str, Any]] = []
    merged_episode_stats: list[dict[str, Any]] = []
    source_manifest: list[dict[str, Any]] = []
    global_episode = 0
    global_frame = 0

    for source in sources:
        source_path: Path = source["path"]
        source_frame = 0
        first_global_episode = global_episode
        first_global_frame = global_frame
        for old_episode, (episode, episode_stats) in enumerate(
            zip(source["episodes"], source["episode_stats"], strict=True)
        ):
            source_parquet = format_path(source_path, data_pattern, old_episode, chunks_size)
            if not source_parquet.is_file():
                raise FileNotFoundError(source_parquet)
            table = pq.read_table(source_parquet)
            length = int(episode["length"])
            if table.num_rows != length:
                raise ValueError(
                    f"Length mismatch for {source_parquet}: metadata={length}, rows={table.num_rows}"
                )
            expected_frame_indices = list(range(length))
            if table["frame_index"].to_pylist() != expected_frame_indices:
                raise ValueError(f"Non-contiguous frame_index in {source_parquet}")
            if table["episode_index"].to_pylist() != [old_episode] * length:
                raise ValueError(f"episode_index mismatch in {source_parquet}")
            expected_source_indices = list(range(source_frame, source_frame + length))
            if table["index"].to_pylist() != expected_source_indices:
                raise ValueError(f"Global source index mismatch in {source_parquet}")

            old_task_indices = [int(value) for value in table["task_index"].to_pylist()]
            try:
                new_task_indices = [
                    global_task_map[source["task_map"][old_index]] for old_index in old_task_indices
                ]
            except KeyError as error:
                raise ValueError(
                    f"Unknown task_index {error.args[0]} in {source_parquet}"
                ) from error

            new_global_indices = list(range(global_frame, global_frame + length))
            table = replace_int_column(table, "episode_index", [global_episode] * length)
            table = replace_int_column(table, "index", new_global_indices)
            table = replace_int_column(table, "task_index", new_task_indices)
            destination_parquet = format_path(staging, data_pattern, global_episode, chunks_size)
            destination_parquet.parent.mkdir(mode=0o777, parents=True, exist_ok=True)
            pq.write_table(table, destination_parquet, compression="snappy")
            destination_parquet.chmod(0o777)

            for camera in cameras:
                source_video = format_path(
                    source_path,
                    video_pattern,
                    old_episode,
                    chunks_size,
                    video_key=camera,
                )
                destination_video = format_path(
                    staging,
                    video_pattern,
                    global_episode,
                    chunks_size,
                    video_key=camera,
                )
                if not source_video.is_file():
                    raise FileNotFoundError(source_video)
                destination_video.parent.mkdir(mode=0o777, parents=True, exist_ok=True)
                shutil.copy2(source_video, destination_video)
                destination_video.chmod(0o777)

            episode_task_texts = [str(text) for text in episode.get("tasks", [])]
            unknown_texts = sorted(set(episode_task_texts) - set(source["task_map"].values()))
            if unknown_texts:
                raise ValueError(f"Unknown episode task text in {source_path}: {unknown_texts}")
            new_episode = dict(episode)
            new_episode["episode_index"] = global_episode
            new_episode["tasks"] = episode_task_texts
            merged_episodes.append(new_episode)

            new_stats_record = dict(episode_stats)
            new_stats_record["episode_index"] = global_episode
            stats = dict(new_stats_record["stats"])
            stats["episode_index"] = scalar_stats([global_episode] * length)
            stats["index"] = scalar_stats(new_global_indices)
            stats["task_index"] = scalar_stats(new_task_indices)
            new_stats_record["stats"] = stats
            merged_episode_stats.append(new_stats_record)

            source_frame += length
            global_frame += length
            global_episode += 1

        if source_frame != int(source["info"]["total_frames"]):
            raise ValueError(
                f"Frame total mismatch in {source_path}: info={source['info']['total_frames']}, "
                f"episodes={source_frame}"
            )
        source_manifest.append(
            {
                "source": str(source_path),
                "source_info_sha256": sha256(source_path / "meta" / "info.json"),
                "source_tasks_sha256": sha256(source_path / "meta" / "tasks.jsonl"),
                "source_episodes_sha256": sha256(source_path / "meta" / "episodes.jsonl"),
                "source_episode_range": [0, len(source["episodes"]) - 1],
                "merged_episode_range": [first_global_episode, global_episode - 1],
                "merged_frame_index_range": [first_global_frame, global_frame - 1],
            }
        )

    merged_info = dict(reference_info)
    merged_info["total_episodes"] = global_episode
    merged_info["total_frames"] = global_frame
    merged_info["total_tasks"] = len(task_texts)
    merged_info["total_videos"] = global_episode * len(cameras)
    merged_info["total_chunks"] = math.ceil(global_episode / chunks_size)
    merged_info["splits"] = {"train": f"0:{global_episode}"}
    write_json(staging / "meta" / "info.json", merged_info)
    write_jsonl(
        staging / "meta" / "tasks.jsonl",
        [{"task_index": index, "task": text} for index, text in enumerate(task_texts)],
    )
    write_jsonl(staging / "meta" / "episodes.jsonl", merged_episodes)
    write_jsonl(staging / "meta" / "episodes_stats.jsonl", merged_episode_stats)
    write_json(
        staging / "meta" / "merge_manifest.json",
        {
            "format": "lerobot-v2.1-merge-manifest-v1",
            "sources": source_manifest,
            "total_episodes": global_episode,
            "total_frames": global_frame,
            "total_tasks": len(task_texts),
            "video_keys": cameras,
        },
    )

    all_files = [path for path in staging.rglob("*") if path.is_file()]
    expected_files = global_episode * (1 + len(cameras)) + 5
    if len(all_files) != expected_files:
        raise RuntimeError(
            f"Output file count mismatch: expected={expected_files}, got={len(all_files)}"
        )
    for path in [staging, *staging.rglob("*")]:
        path.chmod(0o777)
    staging.rename(output)
    print(
        json.dumps(
            {
                "output": str(output),
                "total_episodes": global_episode,
                "total_frames": global_frame,
                "total_tasks": len(task_texts),
                "total_videos": global_episode * len(cameras),
                "total_files": expected_files,
            },
            indent=2,
        )
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("sources", nargs="+", type=Path)
    return parser.parse_args()


def main() -> None:
    os.umask(0)
    args = parse_args()
    source_paths = [path.expanduser().resolve(strict=True) for path in args.sources]
    output = args.output.expanduser().resolve(strict=False)
    if len(set(source_paths)) != len(source_paths):
        raise ValueError("Duplicate source datasets are not allowed")
    merge(source_paths, output)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"merge failed: {error}", file=sys.stderr)
        raise
