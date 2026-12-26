from torch import nn

from model.attention import GroupedQueryAttention
from model.ffn import FeedForwardNetworkSwiGLU
from model.rms import RMSNorm


class TransformerDecoderBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.attn = GroupedQueryAttention(
            d_in=cfg.emb_dim,
            num_heads=cfg.n_heads,
            head_dim=cfg.head_dim,
            num_kv_groups=cfg.n_kv_groups,
            qk_norm=cfg.qk_norm,
            dtype=cfg.dtype
        )
        self.ffn = FeedForwardNetworkSwiGLU(
            emb_dim=cfg.emb_dim,
            device=cfg.device,
            dtype=cfg.dtype
        )
        self.norm1 = RMSNorm(cfg.emb_dim, eps=1e-6)
        self.norm2 = RMSNorm(cfg.emb_dim, eps=1e-6)
    
    def forward(self, x, mask):
        shortcut = x
        x = self.norm1(x)
        x = self.attn(x, mask)
        x = x + shortcut

        shortcut = x 
        x = self.norm2(x)
        x = self.ffn(x)
        x = x + shortcut

        return x 
