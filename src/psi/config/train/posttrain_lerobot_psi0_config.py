from typing import List
from pydantic import BaseModel, Field
from psi.config.config import LaunchConfig
from psi.config.model_psi0 import Psi0ModelConfig
from psi.config.data_lerobot import LerobotDataConfig  # 使用已有的 LeRobot 配置
from psi.config import transform as pt
from psi.config.transform import DataTransform

class DynamicDataTransform(DataTransform):
    repack: pt.LerobotRepackTransform 
    field: pt.ActionStateTransform
    model: pt.Psi0ModelTransform

class DynamicDataConfig(LerobotDataConfig):
    root_dir: str = "/root/pink/ddd/output_g1_v21"
    train_repo_ids: List[str] = [
        "245699c6916d441b996a3865b13a9cb9",
        "cc9e6f7a8c484a1f98d373295b844124",
    ]
    transform: DynamicDataTransform

class DynamicLaunchConfig(LaunchConfig):
    data: DynamicDataConfig
    model: Psi0ModelConfig