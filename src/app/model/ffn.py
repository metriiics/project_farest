import torch
from torch import nn
import torch.nn.functional as F


class FeedForwardNetworkSwiGLU(nn.Module):
    def __init__(self, emb_dim, device, dtype):
        super.__init__()

        opts = dict(bias=False, device=device, dtype=dtype)

        self.gate_proj = nn.Linear(
            emb_dim, 
            3 * emb_dim,
            **opts
        )

        self.up_proj = nn.Linear(
            emb_dim,
            3 * emb_dim,
            **opts
        )

        self.down_proj = nn.Linear(
            3 * emb_dim,
            emb_dim,
            **opts
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(
            F.silu(self.gate_proj(x)) * self.up_proj(x)
        )
