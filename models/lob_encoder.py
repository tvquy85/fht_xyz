"""LOB Encoder module.

The LOB encoder transforms sequences of order book snapshots for each minute
into fixed‑dimensional embeddings using a Transformer encoder. Each snapshot
is a vector of concatenated bid and ask levels. The encoder processes
`snapshots_per_minute` snapshots and outputs an embedding per minute.
"""

from __future__ import annotations

from dataclasses import dataclass
import torch
import torch.nn as nn


@dataclass
class LOBEncoderConfig:
    input_dim: int  # depth * 2
    embed_dim: int
    num_layers: int
    num_heads: int
    dropout: float = 0.1
    max_snapshots: int = 120


class LOBEncoder(nn.Module):
    """Encode order book snapshots into a minute‑level embedding."""

    def __init__(self, cfg: LOBEncoderConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.input_proj = nn.Linear(cfg.input_dim, cfg.embed_dim)
        # Positional embeddings for snapshot index
        self.pos_embedding = nn.Parameter(
            torch.randn(1, cfg.max_snapshots, cfg.embed_dim) * 0.02
        )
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
            Input tensor of shape (batch, window, snapshots, input_dim).

        Returns
        -------
        torch.Tensor
            Tensor of shape (batch, window, embed_dim) representing minute embeddings.
        """
        batch, window, snapshots, features = x.shape
        if snapshots > self.cfg.max_snapshots:
            raise ValueError(
                f"Number of snapshots {snapshots} exceeds max {self.cfg.max_snapshots}"
            )
        # Flatten batch and window for efficient processing
        x_flat = x.view(batch * window, snapshots, features)
        # Project to embed_dim
        x_flat = self.input_proj(x_flat)
        # Add positional embeddings
        pos = self.pos_embedding[:, :snapshots]
        x_flat = x_flat + pos
        # Transformer
        x_enc = self.encoder(x_flat)
        # Mean pool over snapshot dimension
        minute_embed = x_enc.mean(dim=1)  # (batch * window, embed_dim)
        # Reshape back to (batch, window, embed_dim)
        minute_embed = minute_embed.view(batch, window, self.cfg.embed_dim)
        return minute_embed