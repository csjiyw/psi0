from typing import List
from pydantic import BaseModel, Field
from psi.config.config import LaunchConfig
from psi.config.model_psi0 import Psi0ModelConfig
from psi.config.data_lerobot import LerobotDataConfig
from psi.config import transform as pt
from psi.config.transform import DataTransform, A2DLerobotRepackTransform, ActionStateTransform, Psi0ModelTransform

class DynamicDataTransform(DataTransform):
    repack: A2DLerobotRepackTransform
    field: ActionStateTransform
    model: Psi0ModelTransform

class DynamicDataConfig(LerobotDataConfig):
    transform:DynamicDataTransform

class DynamicLaunchConfig(LaunchConfig):
    data: DynamicDataConfig
    model: Psi0ModelConfig