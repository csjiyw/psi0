from pydantic import BaseModel, Field, model_validator
from typing import Any, Optional, Dict, List, TYPE_CHECKING
from psi.config.config import DataConfig



class EgoDexRetargetDataConfig(DataConfig):
    """EgoDex retargeting data config.

    Follows MixedDataConfig pattern: creates EgoDexDataset directly with load_retarget=True,
    wraps in MapStyleDataset for transform chain. No HE data.
    """
    root_dir: str
    upsample_rate: int = 3
    chunk_size: int = 16
    use_delta_actions: bool = True
    load_retarget: bool = True
    data_downsample: Optional[int] = None  # use every N files, mainly for ablation

    def __call__(self, split: str = "train", transform_kwargs={}, **kwargs) -> Any:
        from psi.data.egodex.egodex_dataset import EgoDexDataset
        from psi.data.dataset import Dataset as MapStyleDataset

        dataset = EgoDexDataset(
            data_root=self.root_dir,
            upsample_rate=self.upsample_rate,
            val=(split != "train"),
            chunk_size=self.chunk_size,
            img_history_size=1,
            use_delta_actions=self.use_delta_actions,
            load_retarget=self.load_retarget,
            data_downsample=self.data_downsample or 1,
        )
        return MapStyleDataset(
            self, dataset, transform_kwargs=transform_kwargs, **kwargs
        )

    def mock(self, split: str = "train", transform_kwargs={}, **kwargs) -> Any:
        dataset = self.__call__(split, transform_kwargs=transform_kwargs, **kwargs)
        n_samples = min(10, len(dataset))
        import random

        indices = random.sample(range(len(dataset)), n_samples)
        return [dataset[i] for i in indices]