from typing import Annotated
from pydantic import BaseModel, Field, model_validator
from psi.config.config import LaunchConfig
from psi.config.model_psi0 import Psi0ModelConfig
from psi.config.data_egodex_a2d_2 import EgoDexA2DRetargetDataConfig
from psi.config import transform as pt
from psi.config.transform import DataTransform


class DynamicDataTransform(DataTransform):
    repack: pt.A2DEgoDexRepackTransform
    field: pt.ActionStateTransform
    model: pt.Psi0ModelTransform


class DynamicDataConfig(EgoDexA2DRetargetDataConfig):
    transform: DynamicDataTransform


class DynamicLaunchConfig(LaunchConfig):
    data: DynamicDataConfig
    model: Psi0ModelConfig
