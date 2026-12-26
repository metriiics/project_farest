from dataclasses import dataclass


@dataclass
class TrainConfig:
    batch_size: int
    lr: float
    eval_freq: int
    eval_iter: int
    hellaswag_freq: int
    save_freq: int
    log_freq: int
