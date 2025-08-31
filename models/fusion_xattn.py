"""Cross‑attention fusion module for OHLC and LOB embeddings.

This module fuses the OHLC sequence embeddings and the LOB minute
embedding using a multihead cross‑attention mechanism. The LOB embedding
acts as the query and the OHLC sequence as key/value. The output of the
attention is concatenated with the original LOB embedding and fed
through a small feed‑forward network to produce the fused representation.

The module can be disabled (e.g. for ablations) by setting
`fusion_disabled=True`, in which case it simply concatenates the input
embeddings.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class FusionCrossAttention(nn.Module):
    """Fuse OHLC sequence embeddings with LOB embeddings via cross‑attention."""

    def __init__(
        self,
        embed_dim: int,
        n_heads: int,
        fusion_dim: Optional[int] = None,
        fusion_disabled: bool = False,
    ) -> None:
        super().__init__()
        self.fusion_disabled = fusion_disabled
        self.embed_dim = embed_dim
        if not fusion_disabled:
            self.cross_attn = nn.MultiheadAttention(embed_dim, n_heads, batch_first=False)
            # Feed‑forward network after concatenation
            out_dim = fusion_dim or (embed_dim * 2)
            self.mlp = nn.Sequential(
                nn.Linear(embed_dim * 2, out_dim),
                nn.ReLU(),
                nn.Linear(out_dim, out_dim),
            )
        else:
            out_dim = fusion_dim or (embed_dim * 2)
            self.linear = nn.Linear(embed_dim * 2, out_dim)
        self.output_dim = fusion_dim or (embed_dim * 2)

    def forward(
        self,
        ohlc_seq: torch.Tensor,
        lob_embed: torch.Tensor,
    ) -> torch.Tensor:
        """Compute fused representation.

        Parameters
        ----------
        ohlc_seq: torch.Tensor
            Tensor of shape (batch, seq_len, embed_dim) from OHLC encoder.
        lob_embed: torch.Tensor
            Tensor of shape (batch, embed_dim) from LOB encoder (per minute aggregated).

        Returns
        -------
        torch.Tensor
            Fused embedding of shape (batch, output_dim).
        """
        if self.fusion_disabled:
            # Simple concatenation and linear mapping
            fused = torch.cat([lob_embed, ohlc_seq.mean(dim=1)], dim=-1)
            return self.linear(fused)
        # Prepare for multihead attention: (seq_len, batch, embed)
        seq_len = ohlc_seq.size(1)
        ohlc_transposed = ohlc_seq.transpose(0, 1)
        # Query is lob_embed: (batch, embed) -> (1, batch, embed)
        q = lob_embed.unsqueeze(0)
        # Key/Value from OHLC sequence
        out, _ = self.cross_attn(q, ohlc_transposed, ohlc_transposed)
        attn_out = out.squeeze(0)  # (batch, embed)
        # Concatenate original lob embed and attention output
        fused = torch.cat([lob_embed, attn_out], dim=-1)
        return self.mlp(fused)