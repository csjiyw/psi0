import json
from typing import Any, Optional
from pydantic import model_validator
from psi.config.config import DataConfig
import psi.config.transform as pt

class EgoDexA2DRetargetDataConfig(DataConfig):
    """EgoDex retargeting data config."""
    root_dir: str
    retarget_data_root: str
    upsample_rate: int = 3
    chunk_size: int = 16
    use_delta_actions: bool = True
    load_retarget: bool = True
    data_downsample: Optional[int] = None

    @model_validator(mode="after")
    def load_stats(self):
        if not hasattr(self, "transform") or not isinstance(self.transform.field, pt.ActionStateTransform):
            return self
        if self.transform.field.stat_path:
            with open(self.transform.field.stat_path, "r") as f:
                stats = json.load(f)
                self.transform.field.populate_stats(stats)
        return self

    def __call__(self, split: str = "train", transform_kwargs={}, **kwargs) -> Any:
        from psi.data.egodex.egodex_a2d_dataset import EgoDexA2DDataset
        from psi.data.dataset import Dataset as MapStyleDataset

        dataset = EgoDexA2DDataset(
            data_root=self.root_dir,
            retarget_data_root=self.retarget_data_root,
            upsample_rate=self.upsample_rate,
            val=(split != "train"),
            chunk_size=self.chunk_size,
            img_history_size=1,
            use_delta_actions=self.use_delta_actions,
            load_retarget=self.load_retarget,
            data_downsample=self.data_downsample or 1,
        )
        return MapStyleDataset(self, dataset, transform_kwargs=transform_kwargs, **kwargs)
