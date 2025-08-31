"""Shape tests for model components.

These tests verify that the encoders, fusion module and heads produce
outputs of the expected shapes when given synthetic inputs. Running
these tests helps catch mismatched tensor dimensions early.
"""

import os
import sys
import torch

# Ensure that the project root is on the Python path so that modules can be imported.
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from models.ohlc_encoder import OHLLEncoder, OHLLEncoderConfig
from models.lob_encoder import LOBEncoder, LOBEncoderConfig
from models.fusion_xattn import FusionCrossAttention
from models.heads import MultiTaskHeads


def test_forward_shapes() -> None:
    """Check that forward passes through the encoders and heads return correct shapes."""
    batch = 4
    window_length = 16
    snapshots_per_minute = 60
    depth = 10
    feature_dim = 8
    embed_dim = 32
    num_heads = 4
    # Synthetic OHLC window: (batch, window_length, feature_dim)
    ohlc_win = torch.randn(batch, window_length, feature_dim)
    # Synthetic LOB window: (batch, window_length, snapshots_per_minute, depth*2)
    lob_win = torch.randn(batch, window_length, snapshots_per_minute, depth * 2)
    # Build encoders
    ohlc_cfg = OHLLEncoderConfig(
        input_dim=feature_dim, embed_dim=embed_dim, num_layers=2, num_heads=num_heads, dropout=0.1, max_len=window_length
    )
    ohlc_encoder = OHLLEncoder(ohlc_cfg)
    lob_cfg = LOBEncoderConfig(
        input_dim=depth * 2,
        embed_dim=embed_dim,
        num_layers=2,
        num_heads=num_heads,
        dropout=0.1,
        max_snapshots=snapshots_per_minute,
    )
    lob_encoder = LOBEncoder(lob_cfg)
    fusion = FusionCrossAttention(embed_dim=embed_dim, n_heads=num_heads)
    heads = MultiTaskHeads(fusion.output_dim, hidden_dim=embed_dim * 2)
    # Forward through encoders
    oh_seq = ohlc_encoder.encode_sequence(ohlc_win)
    # Expected shape: (batch, window_length, embed_dim)
    assert oh_seq.shape == (batch, window_length, embed_dim)
    lob_embs = lob_encoder(lob_win)
    # (batch, window_length, embed_dim)
    assert lob_embs.shape == (batch, window_length, embed_dim)
    lob_last = lob_embs[:, -1, :]
    fused = fusion(oh_seq, lob_last)
    # Fused shape: (batch, fusion.output_dim)
    assert fused.shape == (batch, fusion.output_dim)
    logits, ret_pred, risk_pred = heads(fused)
    # Classification logits shape: (batch, 3)
    assert logits.shape == (batch, 3)
    # Regression outputs shape: (batch,)
    assert ret_pred.shape == (batch,) and risk_pred.shape == (batch,)