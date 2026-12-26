from pathlib import Path
import yaml

from .config import Config
from .TrainConfig import TrainConfig
from .ModelConfig import ModelConfig
from .PathConfig import PathConfig


def load_yml(path: Path, section: str, cls):
    with path.open(encoding="utf-8") as file:
        return cls(**yaml.safe_load(file)[section])


def load_config() -> Config:
    root = Path("configs")

    return Config(
        model=load_yml(root / "model_params.yaml", "model", ModelConfig),
        training=load_yml(root / "train_params.yaml", "train", TrainConfig),
        path=load_yml(root / "conf_path.yaml", "path", PathConfig)
    )