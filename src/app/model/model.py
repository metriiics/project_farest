import torch
from torch import nn

from model.decoder_block import TransformerDecoderBlock
from model.rms import RMSNorm


class Model(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.emb_dim, cfg.dtype)

        self.trf_blocks = nn.Sequential(
            [TransformerDecoderBlock(cfg) for _ in range(cfg.n_layers)]
        )

        self.final_norm = RMSNorm(cfg.emb_dim)
        self.out = nn.Linear(
            cfg.emb_dim, cfg.vocab_size, bias=False, dtype=cfg.dtype
        )

    def forward(self, in_idx):
        tok_embeds = self.tok_emb(in_idx)
        x = tok_embeds

        num_tokens = x.shape[1]

        for block in self.trf_blocks:
            x = block(x)

        x = self.final_norm(x)
        logits = self.out(x.to(self.cfg.dtype))
        return logits