from pydantic import BaseModel, Field, model_validator
from typing import Any, Optional, Dict, List, TYPE_CHECKING
from psi.config.config import DataConfig
from pathlib import Path
from psi.utils import resolve_data_path, initialize_overwatch
import os
import json

from psi.config.transform import ActionStateTransform

overwatch = initialize_overwatch(__name__)


class G1A2DMixDataConfig(DataConfig):
    """
    G1 LeRobot v21 + EgoDex A2D retargeted mix data configuration.

    Follows MixedRepackTransform pattern:
      - G1 data uses LeRobotDataset directly (no wrapper)
      - A2D data uses EgoDexA2DDataset directly
      - MixedRepackTransform dispatches based on dataset_name
    """
    root_dir: str
    train_repo_ids: List[str] = Field(default_factory=list)
    val_repo_ids: List[str] = Field(default_factory=list)

    # EgoDex A2D settings
    egodex_a2d: dict[str, Any] = Field(default_factory=lambda: {
        "root_dir": "/huggingface/huggingface/data/psi0_data/egodex",
        "retarget_root_dir": "/huggingface/huggingface/data/psi0_data/egodex_retargeted_a2d",
        "ratio": 0.5,
        "upsample_rate": 3,
    })

    # Mix settings
    sampler: str = "token_mixture"  # or "batch_mixture"
    tokens_per_device: int = 2048

    @model_validator(mode="after")
    def check_repo_ids(self):
        if len(self.train_repo_ids) == 0:
            raise ValueError("train_repo_ids must be provided")
        if len(self.val_repo_ids) == 0:
            self.val_repo_ids = [self.train_repo_ids[0]]
        return self

    @model_validator(mode="after")
    def load_stats(self):
        """Auto-load G1 stats for normalization (like G1LerobotDataConfig)"""
        if not isinstance(self.transform.field, (ActionStateTransform,)):
            return self

        # Try to load stats from LeRobot meta
        stat_paths_to_try = [
            Path(self.root_dir) / self.train_repo_ids[0] / "meta" / "stats.json",
            Path(self.root_dir) / self.train_repo_ids[0] / "stats.json",
        ]

        if self.transform.field.stat_path:
            if Path(self.transform.field.stat_path).is_absolute():
                stat_paths_to_try.insert(0, Path(self.transform.field.stat_path))
            else:
                stat_paths_to_try.insert(0, resolve_data_path(
                    Path(self.root_dir) / self.train_repo_ids[0] / self.transform.field.stat_path
                ))

        for fpath in stat_paths_to_try:
            if os.path.exists(fpath):
                try:
                    with open(fpath, "r") as f:
                        stats = json.load(f)
                    # Use populate_stats_for_lerobot if available (G1A2DActionStateTransform)
                    if hasattr(self.transform.field, 'populate_stats_for_lerobot'):
                        self.transform.field.populate_stats_for_lerobot(stats)
                    else:
                        self.transform.field.populate_stats(stats)
                    overwatch.info(f"Loaded stats from {fpath}")
                    return self
                except Exception as e:
                    overwatch.warning(f"Failed to load stats from {fpath}: {e}")
                    continue

        overwatch.warning("No stats file found, normalization will not be applied")
        return self

    def __call__(self, split: str = "train", transform_kwargs={}, **kwargs) -> Any:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
        from psi.data.egodex.egodex_a2d_dataset import EgoDexA2DDataset
        from psi.data.dataset import Dataset as MapStyleDataset
        from psi.data.dataset import MixtureDataset

        if split == "val":
            # For validation, return only G1 dataset
            repo = self.val_repo_ids[0]
            root = resolve_data_path(f"{self.root_dir}/{repo}")
            # Follow data_mix pattern: no delta_timestamps (chunk=1),
            # let transform pipeline handle chunking/masking
            g1_ds = LeRobotDataset(repo_id=repo, root=root)
            return MapStyleDataset(self, g1_ds, transform_kwargs=transform_kwargs)

        # G1 v21 LeRobot dataset (direct, no wrapper, chunk=1)
        repo = self.train_repo_ids[0]
        root = resolve_data_path(f"{self.root_dir}/{repo}")
        g1_ds = LeRobotDataset(repo_id=repo, root=root)
        g1_dataset = MapStyleDataset(self, g1_ds, transform_kwargs=transform_kwargs)

        # EgoDex A2D retargeted dataset
        egodex_ds = EgoDexA2DDataset(
            data_root=self.egodex_a2d["root_dir"],
            retarget_data_root=self.egodex_a2d["retarget_root_dir"],
            upsample_rate=self.egodex_a2d.get("upsample_rate", 3),
            val=False,
            chunk_size=16,
            img_history_size=1,
            use_delta_actions=True,
            load_retarget=True,
        )
        egodex_dataset = MapStyleDataset(
            self, egodex_ds, transform_kwargs=transform_kwargs,
        )

        # Build mixture
        mixed_dataset = MixtureDataset({
            g1_dataset: self.egodex_a2d["ratio"],
            egodex_dataset: 1.0 - self.egodex_a2d["ratio"],
        }, num_samples_per_epoch=2 * len(egodex_dataset))

        # Token mixture: set dataset specs for proper sampling
        if self.sampler == "token_mixture":
            from psi.data.sampler import DatasetSpec
            dataset_specs = [
                DatasetSpec(
                    dataset_length=g1_dataset.dataset_length,
                    prob=self.egodex_a2d["ratio"],
                    image_size=(480, 640),  # G1 head camera
                    tokens_per_image=18 * 20,
                ),
                DatasetSpec(
                    dataset_length=egodex_dataset.dataset_length,
                    prob=1.0 - self.egodex_a2d["ratio"],
                    image_size=(270, 480),  # EgoDex egocentric
                    tokens_per_image=18 * 20,
                ),
            ]
            mixed_dataset.specs = dataset_specs

        return mixed_dataset


class G1A2DMixG1OnlyDataConfig(DataConfig):
    """G1 v21 only data configuration (for single-dataset training)"""
    root_dir: str
    train_repo_ids: List[str] = Field(default_factory=list)
    val_repo_ids: List[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_repo_ids(self):
        if len(self.train_repo_ids) == 0:
            raise ValueError("train_repo_ids must be provided")
        if len(self.val_repo_ids) == 0:
            self.val_repo_ids = [self.train_repo_ids[0]]
        return self

    def __call__(self, split: str = "train", transform_kwargs={}, **kwargs) -> Any:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
        from psi.data.dataset import Dataset as MapStyleDataset

        # Follow data_mix pattern: no delta_timestamps (chunk=1)
        repo = self.train_repo_ids[0]
        root = resolve_data_path(f"{self.root_dir}/{repo}")
        g1_ds = LeRobotDataset(repo_id=repo, root=root)
        return MapStyleDataset(self, g1_ds, transform_kwargs=transform_kwargs)
