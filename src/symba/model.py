"""A small encoder-decoder Transformer.

The same architecture is used for the vanilla baseline and for every
physics-informed variant: the physics enters through the data representation,
the training data and the decoding, never through a bigger network. That keeps
the comparison fair (same parameter count, same budget).
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class ModelConfig:
    d_model: int = 128
    n_heads: int = 4
    n_enc: int = 2
    n_dec: int = 2
    d_ff: int = 256
    dropout: float = 0.1
    max_len: int = 4096


class SinusoidalPositions(nn.Module):
    def __init__(self, d_model: int, max_len: int):
        super().__init__()
        pos = torch.arange(max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[: x.size(1)].unsqueeze(0)


class Seq2SeqTransformer(nn.Module):
    def __init__(self, src_vocab: int, tgt_vocab: int, pad_src: int, pad_tgt: int, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.pad_src, self.pad_tgt = pad_src, pad_tgt
        self.src_emb = nn.Embedding(src_vocab, cfg.d_model, padding_idx=pad_src)
        self.tgt_emb = nn.Embedding(tgt_vocab, cfg.d_model, padding_idx=pad_tgt)
        self.pos = SinusoidalPositions(cfg.d_model, cfg.max_len)
        self.drop = nn.Dropout(cfg.dropout)
        with warnings.catch_warnings():  # nested-tensor fast path is unused with pre-LN
            warnings.simplefilter("ignore", UserWarning)
            self.transformer = nn.Transformer(
                d_model=cfg.d_model, nhead=cfg.n_heads,
                num_encoder_layers=cfg.n_enc, num_decoder_layers=cfg.n_dec,
                dim_feedforward=cfg.d_ff, dropout=cfg.dropout,
                batch_first=True, norm_first=True,
            )
        self.out = nn.Linear(cfg.d_model, tgt_vocab)
        self.scale = math.sqrt(cfg.d_model)

    def encode(self, src: torch.Tensor):
        mask = src == self.pad_src
        h = self.drop(self.pos(self.src_emb(src) * self.scale))
        return self.transformer.encoder(h, src_key_padding_mask=mask), mask

    def decode(self, tgt_in: torch.Tensor, memory: torch.Tensor, src_mask: torch.Tensor) -> torch.Tensor:
        t = tgt_in.size(1)
        causal = torch.triu(torch.ones(t, t, dtype=torch.bool, device=tgt_in.device), diagonal=1)
        h = self.drop(self.pos(self.tgt_emb(tgt_in) * self.scale))
        h = self.transformer.decoder(
            h, memory, tgt_mask=causal,
            tgt_key_padding_mask=tgt_in == self.pad_tgt,
            memory_key_padding_mask=src_mask,
        )
        return self.out(h)

    def step(self, last: torch.Tensor, t: int, cache: list, memory: torch.Tensor, src_mask: torch.Tensor):
        """Logits for the next token given only the newest one. ``cache`` holds one
        entry per decoder layer (None at the start) and is updated in place. Same
        result as ``decode`` on the full prefix, without recomputing that prefix."""
        h = self.drop(self.tgt_emb(last).unsqueeze(1) * self.scale + self.pos.pe[t])
        for i, layer in enumerate(self.transformer.decoder.layers):
            x = layer.norm1(h)
            cache[i] = x if cache[i] is None else torch.cat([cache[i], x], 1)
            h = h + layer.self_attn(x, cache[i], cache[i], need_weights=False)[0]
            h = h + layer.multihead_attn(layer.norm2(h), memory, memory, key_padding_mask=src_mask, need_weights=False)[0]
            h = h + layer.linear2(layer.activation(layer.linear1(layer.norm3(h))))
        return self.out(self.transformer.decoder.norm(h))[:, 0]

    def forward(self, src: torch.Tensor, tgt_in: torch.Tensor) -> torch.Tensor:
        memory, src_mask = self.encode(src)
        return self.decode(tgt_in, memory, src_mask)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
