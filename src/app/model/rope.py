import torch
from torch import nn


class RotaryPositionEmbedding(nn.Module):
    def __init__(self, cfg):
        super().__init__()

        if cfg.head_dim % 2 != 0:
            raise ValueError("head_dim must be even")

        inv_freq = 1.0 / (
            cfg.theta ** (
                torch.arange(0, cfg.head_dim, 2, dtype=torch.float32)
                / cfg.head_dim
            )
        )

        self.register_buffer(
            "inv_freq",
            inv_freq,
            persistent=False
        )

    @staticmethod
    def rotate_half(x):
        x1, x2 = x.chunk(2, dim=-1)

        return torch.cat((-x2, x1), dim=-1)


    def forward(self, q, k):
        positions = torch.arange(
            q.shape[-2], 
            dtype=torch.float32,
            device=q.device
        )

        angles = torch.outer(positions, self.inv_freq.float())
        angles = torch.cat([angles, angles], dim=-1)

        cos = torch.cos(angles).to(dtype=q.dtype)
        sin = torch.sin(angles).to(dtype=q.dtype)

        q_rot = q * cos + self.rotate_half(q) * sin
        k_rot = k * cos + self.rotate_half(k) * sin

        return q_rot, k_rot