import torch
from torch import nn

class RMSNorm(nn.Module):
    def __init__(self, emb_dim, eps=1e-6, up_cast_to_fp32=True):
        super().__init__()
        self.eps = eps
        self.qwen3_compatible = up_cast_to_fp32
        self.scale = nn.Parameter(torch.ones(emb_dim))

    def forward(self, x):
        input_dtype = x.dtype

        if self.up_cast_to_fp32:
            x = x.to(torch.float32)

        variance = x.pow(2).mean(dim=-1, keepdim=True)
        norm_x = x * torch.rsqrt(variance + self.eps)
        norm_x = norm_x * self.scale

        return norm_x.to(input_dtype)