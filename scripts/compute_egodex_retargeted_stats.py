#!/usr/bin/env python3
"""
Create LeRobotDataset from EgoDex retargeted A2D data in parallel.

Each task directory (e.g., test/add_remove_lid/) is processed as a separate task.
Tasks run in parallel worker processes, then stats are aggregated.

Output: <output_dir>/meta/stats.json — same struct as /root/Psi0/data/a2d_v21/.../meta/stats.json
"""

import json
import logging
import os
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from datasets import disable_progress_bar
from tqdm import tqdm

disable_progress_bar()

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.compute_stats import aggregate_stats
from lerobot.datasets.utils import write_json

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

retarget_data_root = Path("/huggingface/huggingface/data/psi0_data/egodex_retargeted_a2d_2")
output_dir = Path("/huggingface/huggingface/data/psi0_data/egodex_retargeted_a2d_2_lerobot")
fps: int = 30
NUM_WORKERS: int = 32


# =============================================================================
# Reorder function
# =============================================================================

def reorder_a2d_actions(actions: np.ndarray) -> np.ndarray:
    return np.concatenate([
        actions[:, 1:2],    # body_lift_pitch
        actions[:, 0:1],
        actions[:, 2:9],    # left_arm
        actions[:, 10:17],  # right_arm
        actions[:, 9:10],   # left_gripper
        actions[:, 17:18],  # right_gripper
        actions[:, 18:20],  # head_yaw_pitch
    ], axis=1)


# =============================================================================
# Create one task dataset (runs in worker process)
# =============================================================================

def create_task_dataset(
    task_name: str,
    npy_paths: List[Path],
    task_output_dir: Path,
    features: Dict,
    task_index: int,
) -> Dict[str, Any]:
    """Create a LeRobotDataset for one task. Returns result dict."""
    result = {
        "task": task_name,
        "success": False,
        "frames": 0,
        "episodes": len(npy_paths),
        "error": None,
        "dataset_path": None,
    }

    try:
        # Clean task output dir if exists - handle nested dirs from failed runs
        if task_output_dir.exists():
            shutil.rmtree(task_output_dir, ignore_errors=True)


        dataset = LeRobotDataset.create(
            repo_id=task_name,
            root=task_output_dir,
            fps=fps,
            features=features,
            robot_type="a2d",
            use_videos=False,
        )

        for ep_idx, npy_path in enumerate(npy_paths):
            try:
                qpos = np.load(npy_path)
                if qpos.ndim != 2 or qpos.shape[1] < 20:
                    continue
                raw = qpos[:, :20].astype(np.float32)
                data = reorder_a2d_actions(raw)
                T = data.shape[0]

                for frame_idx in range(T):
                    frame = {
                        "observation.state": data[frame_idx],
                        # "action": data[frame_idx],
                    }
                    dataset.add_frame(frame, task=task_name)
                dataset.save_episode()
            except Exception as e:
                logger.warning(f"  Failed {npy_path.name}: {e}")

        result["frames"] = dataset.meta.total_frames
        result["success"] = True
        result["dataset_path"] = str(task_output_dir)

    except Exception as e:
        result["error"] = f"{e}"
        logger.error(f"Failed task {task_name}: {e}")

    return result


# =============================================================================
# Main
# =============================================================================

def main():
    print("=" * 80)
    print("EgoDex Retargeted A2D -> Per-Task LeRobotDatasets + stats (parallel)")
    print(f"Data root:    {retarget_data_root}")
    print(f"Output root:  {output_dir}")
    print(f"FPS:          {fps}  |  Workers: {NUM_WORKERS}")
    print("=" * 80)

    if output_dir.exists():
        shutil.rmtree(output_dir)

    features = {
        "observation.state": {"dtype": "float32", "shape": (20,)},
        # "action": {"dtype": "float32", "shape": (20,)},
    }

    # Group npy files by task directory, splitting large tasks into chunks
    MAX_EPISODES_PER_TASK: int = 500
    task_files: Dict[str, List[Path]] = {}

    for root, dirs, files in os.walk(retarget_data_root):
        for f in files:
            if f.endswith("_retargeted.npy"):
                task_dir = Path(root).relative_to(retarget_data_root)
                base_task_name = f"{task_dir.parent.name}/{task_dir.name}"
                if base_task_name not in task_files:
                    task_files[base_task_name] = []
                task_files[base_task_name].append(Path(root) / f)

    # Sort files within each base task, then split into chunks
    task_names_all = []
    chunked_task_files: Dict[str, List[Path]] = {}

    for base_task_name in sorted(task_files.keys()):
        files = sorted(task_files[base_task_name])
        if len(files) <= MAX_EPISODES_PER_TASK:
            chunked_task_files[base_task_name] = files
            task_names_all.append(base_task_name)
        else:
            num_chunks = (len(files) + MAX_EPISODES_PER_TASK - 1) // MAX_EPISODES_PER_TASK
            for chunk_idx in range(num_chunks):
                start = chunk_idx * MAX_EPISODES_PER_TASK
                end = min(start + MAX_EPISODES_PER_TASK, len(files))
                chunk_name = f"{base_task_name}/task_{chunk_idx + 1}"
                chunked_task_files[chunk_name] = files[start:end]
                task_names_all.append(chunk_name)

    total_files = sum(len(v) for v in chunked_task_files.values())
    print(f"\nFound {len(task_names_all)} tasks (max {MAX_EPISODES_PER_TASK} episodes each), {total_files} files total")
    for tn in task_names_all:
        print(f"  {tn}: {len(chunked_task_files[tn])} files")

    # Show per-task summary
    print(f"\nTasks to process: {len(task_names_all)}")
    large_tasks = [tn for tn in task_names_all if len(chunked_task_files[tn]) > 100]
    if large_tasks:
        print(f"  Large tasks (>100 eps): {len(large_tasks)}")
        for tn in large_tasks[:10]:
            print(f"    {tn}: {len(chunked_task_files[tn])} files")

    # Process tasks in parallel
    print(f"\nProcessing tasks with {NUM_WORKERS} workers...")

    task_datasets_dir = output_dir / "task_datasets"
    task_datasets_dir.mkdir(parents=True, exist_ok=True)

    success_tasks = []
    failed_tasks = []
    total_frames = 0

    with ProcessPoolExecutor(max_workers=NUM_WORKERS) as executor:
        futures = {}
        for i, task_name in enumerate(task_names_all):
            task_out = task_datasets_dir / task_name
            futures[executor.submit(
                create_task_dataset,
                task_name,
                chunked_task_files[task_name],
                task_out,
                features,
                i,
            )] = task_name

        pbar = tqdm(total=len(futures), desc="Tasks")
        for fut in as_completed(futures):
            res = fut.result()
            if res["success"]:
                success_tasks.append(res)
                total_frames += res["frames"]
            else:
                failed_tasks.append(res)
            pbar.update(1)
        pbar.close()

    print(f"\n{'=' * 70}")
    print(f"Tasks complete: {len(success_tasks)}/{len(task_names_all)}")
    if failed_tasks:
        print(f"Failed: {len(failed_tasks)}")
    print(f"{'=' * 70}")

    # Aggregate stats from all task datasets using LeRobot's aggregate_stats
    print("\nAggregating stats from all tasks using aggregate_stats...")
    merged_datasets = []
    for task_res in sorted(success_tasks, key=lambda x: x["task"]):
        ep_dir = Path(task_res["dataset_path"])
        merged_datasets.append(LeRobotDataset(root=str(ep_dir), repo_id=ep_dir.name))

    all_task_stats = [ds.meta.stats for ds in merged_datasets]
    output_stats = aggregate_stats(all_task_stats)

    # Convert numpy arrays to lists for JSON serialization
    def to_native(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, dict):
            return {k: to_native(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [to_native(v) for v in obj]
        return obj

    output_stats = to_native(output_stats)

    # Save final stats.json
    meta_dir = output_dir / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)
    stats_path = meta_dir / "stats.json"
    write_json(output_stats, stats_path)

    # Copy to retarget_data_root/meta/
    src_dir = retarget_data_root / "meta"
    src_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(stats_path, src_dir / "stats.json")

    print(f"\n{'=' * 80}")
    print("Done!")
    print(f"  Output:       {output_dir}")
    print(f"  Task datasets:{task_datasets_dir}")
    print(f"  Stats:        {stats_path}")
    print(f"  Tasks:        {len(success_tasks)}")
    print(f"  Total frames: {total_frames}")
    print(f"  Stats keys:   {list(output_stats.keys())}")
    print(f"{'=' * 80}")


if __name__ == "__main__":
    main()
