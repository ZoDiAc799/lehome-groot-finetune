#!/usr/bin/env python3
"""
Convert LeHome v3.0 dataset to GR00T-compatible v2.1 format.

This script converts the merged LeHome challenge dataset (LeRobot v3.0 format)
to the v2.1 format expected by GR00T N1.6 for fine-tuning, and adds the
required modality.json file.

Usage:
    python scripts/convert_lehome_to_groot.py \
        --src /path/to/four_types_merged \
        --dst /path/to/output_dataset
"""

import argparse
import json
import math
import shutil
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from tqdm import tqdm


# GR00T v2.1 path templates
V21_DATA_PATH = "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
V21_VIDEO_PATH = "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"

# v3.0 path templates
V30_DATA_PATH = "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"
V30_VIDEO_PATH = "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"


def load_episode_records(src: Path) -> list[dict]:
    """Load episode metadata from v3.0 episodes parquet files."""
    episodes_dir = src / "meta" / "episodes"
    pq_paths = sorted(episodes_dir.glob("chunk-*/file-*.parquet"))
    if not pq_paths:
        raise FileNotFoundError(f"No episode parquet files in {episodes_dir}")

    records = []
    for pq_path in pq_paths:
        table = pq.read_table(pq_path)
        records.extend(table.to_pylist())

    records.sort(key=lambda r: int(r["episode_index"]))
    return records


def convert_info(src: Path, dst: Path, episode_records: list[dict], video_keys: list[str]) -> None:
    """Convert info.json from v3.0 to v2.1 schema."""
    with open(src / "meta" / "info.json") as f:
        info = json.load(f)

    total_episodes = info.get("total_episodes", len(episode_records))
    chunks_size = info.get("chunks_size", 1000)

    info["codebase_version"] = "v2.1"
    info["data_path"] = V21_DATA_PATH
    info["video_path"] = V21_VIDEO_PATH if video_keys else None

    # Remove v3-specific fields
    info.pop("data_files_size_in_mb", None)
    info.pop("video_files_size_in_mb", None)

    # Remove depth feature (not used by GR00T)
    info["features"].pop("observation.top_depth", None)

    # Clean per-feature metadata
    for key, ft in info["features"].items():
        if ft.get("dtype") != "video":
            ft.pop("fps", None)

    info["total_chunks"] = math.ceil(total_episodes / chunks_size) if total_episodes > 0 else 0
    info["total_videos"] = total_episodes * len(video_keys)

    out_path = dst / "meta" / "info.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(info, f, indent=2)

    print(f"  Wrote info.json (v2.1, {total_episodes} episodes, {len(video_keys)} video keys)")


def convert_tasks(src: Path, dst: Path) -> None:
    """Convert tasks.parquet to tasks.jsonl."""
    tasks_path = src / "meta" / "tasks.parquet"
    table = pq.read_table(tasks_path)
    rows = table.to_pylist()

    out_path = dst / "meta" / "tasks.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with open(out_path, "w") as f:
        for row in rows:
            # v3.0 stores task text as __index_level_0__
            task_text = row.get("__index_level_0__", row.get("task", "fold the garment"))
            task_index = row.get("task_index", 0)
            f.write(json.dumps({"task_index": int(task_index), "task": str(task_text)}) + "\n")

    print(f"  Wrote tasks.jsonl ({len(rows)} tasks)")


def convert_episodes(dst: Path, episode_records: list[dict]) -> None:
    """Convert episode metadata to episodes.jsonl."""
    out_path = dst / "meta" / "episodes.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with open(out_path, "w") as f:
        for record in episode_records:
            tasks = record.get("tasks", ["fold the garment on the table"])
            # Convert numpy arrays to lists if needed
            if hasattr(tasks, "tolist"):
                tasks = tasks.tolist()
            entry = {
                "episode_index": int(record["episode_index"]),
                "tasks": tasks,
                "length": int(record["length"]),
            }
            f.write(json.dumps(entry) + "\n")

    print(f"  Wrote episodes.jsonl ({len(episode_records)} episodes)")


def convert_data(src: Path, dst: Path, episode_records: list[dict], chunks_size: int) -> None:
    """Split consolidated parquet files into per-episode parquet files."""
    print("  Converting data parquets...")

    # Group episodes by their source file
    grouped = defaultdict(list)
    for record in episode_records:
        key = (int(record["data/chunk_index"]), int(record["data/file_index"]))
        grouped[key].append(record)

    for (chunk_idx, file_idx), records in tqdm(grouped.items(), desc="  Data files"):
        src_path = src / V30_DATA_PATH.format(chunk_index=chunk_idx, file_index=file_idx)
        if not src_path.exists():
            raise FileNotFoundError(f"Missing: {src_path}")

        table = pq.read_table(src_path)
        records = sorted(records, key=lambda r: int(r["dataset_from_index"]))
        file_offset = int(records[0]["dataset_from_index"])

        for record in records:
            ep_idx = int(record["episode_index"])
            start = int(record["dataset_from_index"]) - file_offset
            stop = int(record["dataset_to_index"]) - file_offset
            length = stop - start

            if length <= 0:
                raise ValueError(f"Invalid episode length: ep={ep_idx}, len={length}")

            episode_table = table.slice(start, length)

            dest_chunk = ep_idx // chunks_size
            dest_path = dst / V21_DATA_PATH.format(episode_chunk=dest_chunk, episode_index=ep_idx)
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(episode_table, dest_path)


def extract_video_segment(src: Path, dst: Path, start: float, end: float) -> None:
    """Extract a video segment using ffmpeg stream copy."""
    duration = max(end - start, 1e-6)
    dst.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-ss", f"{start:.6f}",
        "-i", str(src),
        "-t", f"{duration:.6f}",
        "-c", "copy",
        "-avoid_negative_ts", "1",
        "-y", str(dst),
    ]

    subprocess.run(cmd, check=True, timeout=300, capture_output=True, text=True)


def convert_videos(src: Path, dst: Path, episode_records: list[dict],
                    video_keys: list[str], chunks_size: int) -> None:
    """Split concatenated MP4 files into per-episode videos."""
    if not video_keys:
        print("  No video keys found, skipping video conversion")
        return

    print(f"  Converting videos for {len(video_keys)} camera views...")

    for video_key in video_keys:
        # Group episodes by their source video file
        chunk_col = f"videos/{video_key}/chunk_index"
        file_col = f"videos/{video_key}/file_index"

        grouped = defaultdict(list)
        for record in episode_records:
            if chunk_col in record and file_col in record:
                c = record.get(chunk_col)
                fi = record.get(file_col)
                if c is not None and fi is not None:
                    grouped[(int(c), int(fi))].append(record)

        for (chunk_idx, file_idx), records in tqdm(
            grouped.items(), desc=f"  Videos ({video_key.split('.')[-1]})"
        ):
            src_path = src / V30_VIDEO_PATH.format(
                video_key=video_key, chunk_index=chunk_idx, file_index=file_idx
            )
            if not src_path.exists():
                raise FileNotFoundError(f"Missing video: {src_path}")

            from_ts_key = f"videos/{video_key}/from_timestamp"
            to_ts_key = f"videos/{video_key}/to_timestamp"

            records = sorted(records, key=lambda r: float(r[from_ts_key]))

            for record in records:
                ep_idx = int(record["episode_index"])
                start = float(record[from_ts_key])
                end = float(record[to_ts_key])

                dest_chunk = ep_idx // chunks_size
                dest_path = dst / V21_VIDEO_PATH.format(
                    episode_chunk=dest_chunk, video_key=video_key, episode_index=ep_idx
                )
                extract_video_segment(src_path, dest_path, start, end)


def create_modality_json(dst: Path) -> None:
    """Create the GR00T-specific modality.json for SO101 dual-arm."""
    modality = {
        "state": {
            "left_arm": {"start": 0, "end": 6},
            "right_arm": {"start": 6, "end": 12},
        },
        "action": {
            "left_arm": {"start": 0, "end": 6},
            "right_arm": {"start": 6, "end": 12},
        },
        "video": {
            "top": {"original_key": "observation.images.top_rgb"},
            "left_wrist": {"original_key": "observation.images.left_rgb"},
            "right_wrist": {"original_key": "observation.images.right_rgb"},
        },
        "annotation": {
            "human.task_description": {"original_key": "task_index"},
        },
    }

    out_path = dst / "meta" / "modality.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(modality, f, indent=4)

    print("  Wrote modality.json")


def copy_stats(src: Path, dst: Path) -> None:
    """Copy existing stats.json (will be regenerated later with GR00T's tool)."""
    src_stats = src / "meta" / "stats.json"
    if src_stats.exists():
        dst_stats = dst / "meta" / "stats.json"
        dst_stats.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_stats, dst_stats)
        print("  Copied stats.json (will regenerate with GR00T stats tool)")


def main():
    parser = argparse.ArgumentParser(description="Convert LeHome v3.0 to GR00T v2.1 format")
    parser.add_argument("--src", type=str, required=True, help="Path to source v3.0 dataset")
    parser.add_argument("--dst", type=str, required=True, help="Path to output v2.1 dataset")
    args = parser.parse_args()

    src = Path(args.src)
    dst = Path(args.dst)

    if not src.is_dir():
        raise FileNotFoundError(f"Source dataset not found: {src}")

    # Load source metadata
    with open(src / "meta" / "info.json") as f:
        info = json.load(f)

    print(f"Source dataset: {src}")
    print(f"  Version: {info['codebase_version']}")
    print(f"  Episodes: {info['total_episodes']}")
    print(f"  Frames: {info['total_frames']}")

    episode_records = load_episode_records(src)
    video_keys = [k for k, ft in info["features"].items() if ft.get("dtype") == "video"]
    chunks_size = info.get("chunks_size", 1000)

    print(f"  Video keys: {video_keys}")
    print(f"  Chunks size: {chunks_size}")
    print()

    # Create output directory
    dst.mkdir(parents=True, exist_ok=True)

    # Step 1: Convert metadata
    print("[1/6] Converting info.json...")
    convert_info(src, dst, episode_records, video_keys)

    print("[2/6] Converting tasks...")
    convert_tasks(src, dst)

    print("[3/6] Converting episode metadata...")
    convert_episodes(dst, episode_records)

    print("[4/6] Converting data parquets (splitting into per-episode files)...")
    convert_data(src, dst, episode_records, chunks_size)

    print("[5/6] Converting videos (splitting into per-episode files)...")
    convert_videos(src, dst, episode_records, video_keys, chunks_size)

    print("[6/6] Creating modality.json and copying stats...")
    create_modality_json(dst)
    copy_stats(src, dst)

    print()
    print(f"Conversion complete! Output: {dst}")
    print(f"Next steps:")
    print(f"  1. Generate GR00T stats: python /home/ubuntu/Isaac-GR00T/gr00t/data/stats.py {dst} NEW_EMBODIMENT")
    print(f"  2. Fine-tune: see scripts/run_finetune.sh")


if __name__ == "__main__":
    main()
