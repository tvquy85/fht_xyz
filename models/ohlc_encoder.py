"""OHLC Encoder module.

This module defines a neural network that encodes sequences of
minute‑level OHLC feature vectors into a fixed‑dimensional embedding.
We use a Transformer encoder with learned positional embeddings.
"""

from __future__ import annotations

from dataclasses import dataclass
import torch
import torch.nn as nn


@dataclass
class OHLLEncoderConfig:
    input_dim: int
    embed_dim: int
    num_layers: int
    num_heads: int
    dropout: float = 0.1
    max_len: int = 64


class OHLLEncoder(nn.Module):
    """Encode a sequence of OHLC feature vectors using a Transformer encoder."""

    def __init__(self, cfg: OHLLEncoderConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.input_proj = nn.Linear(cfg.input_dim, cfg.embed_dim)
        # Positional embedding
        self.pos_embedding = nn.Parameter(
            torch.randn(1, cfg.max_len, cfg.embed_dim) * 0.02
        )
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=cfg.embed_dim,
            nhead=cfg.num_heads,
            dim_feedforward=cfg.embed_dim * 4,
            dropout=cfg.dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=cfg.num_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Parameters
        ----------
        x: torch.Tensor
            Tensor of shape (batch_size, seq_len, input_dim).

        Returns
        -------
        torch.Tensor
            Encoded representation of shape (batch_size, embed_dim).
        """
        batch_size, seq_len, _ = x.shape
        if seq_len > self.cfg.max_len:
            raise ValueError(
                f"Sequence length {seq_len} exceeds maximum {self.cfg.max_len}."
            )
        # Project input to embed_dim
        # Project input to embed_dim and add positional embeddings
        x_proj = self.input_proj(x)
        pos_emb = self.pos_embedding[:, :seq_len]
        x_proj = x_proj + pos_emb
        # Pass through transformer encoder (batch_first=True)
        seq_out = self.encoder(x_proj)
        # Aggregate by mean over sequence
        out = seq_out.mean(dim=1)
        return out

    def encode_sequence(self, x: torch.Tensor) -> torch.Tensor:
        """Encode a sequence and return contextualised embeddings.

        Parameters
        ----------
        x: torch.Tensor
            Input tensor of shape (batch, seq_len, input_dim).

        Returns
        -------
        torch.Tensor
            Sequence of embeddings of shape (batch, seq_len, embed_dim).
        """
        batch_size, seq_len, _ = x.shape
        if seq_len > self.cfg.max_len:
            raise ValueError(f"Sequence length {seq_len} exceeds maximum {self.cfg.max_len}.")
        x_proj = self.input_proj(x)
        pos_emb = self.pos_embedding[:, :seq_len]
        x_proj = x_proj + pos_emb
        seq_out = self.encoder(x_proj)
        return seq_out