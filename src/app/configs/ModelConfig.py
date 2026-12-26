from dataclasses import dataclass


@dataclass
class ModelConfig:
    vocab_size: int
    context_length: int
    emb_dim: int
    n_heads: int
    n_layers: int
    qkv_bias: bool
    drop_rate: float = 0.0
