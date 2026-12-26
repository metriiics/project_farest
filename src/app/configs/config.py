from dataclasses import dataclass

from .ModelConfig import ModelConfig
from .TrainConfig import TrainConfig
from .PathConfig import PathConfig


@dataclass
class Config:
    model: ModelConfig
    training: TrainConfig
    path: PathConfig