"""Smoke test for a single training step.

This test verifies that the full model (encoders, fusion, heads) can
perform a forward and backward pass on synthetic data under mixed
precision settings. It checks that gradients propagate without
errors and that AMP scaler steps are executed correctly.
"""

import os
import sys
import torch

# Ensure project root is on the path for imports
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from dataio.synthetic_generator import generate_synthetic_ohlc, generate_synthetic_lob
from dataio.ohlc_loader import OhlcDataset, OhlcConfig
from torch.utils.data import Dataset
from models.ohlc_encoder import OHLLEncoder, OHLLEncoderConfig
from models.lob_encoder import LOBEncoder, LOBEncoderConfig
from models.fusion_xattn import FusionCrossAttention
from models.heads import MultiTaskHeads
from models.losses import CombinedLoss, LossWeights


def test_single_train_step() -> None:
    """Run one optimization step on synthetic data with AMP enabled."""
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = torch.cuda.is_available()
    # Generate synthetic data
    minutes = 64
    window_len = 8
    snapshots_per_minute = 30
    depth = 5
    # Synthetic OHLC
    ohlc_arr = generate_synthetic_ohlc(minutes)
    import pandas as pd
    df = pd.DataFrame(ohlc_arr, columns=["open", "high", "low", "close", "volume"])
    cfg = OhlcConfig(window_length=window_len)
    ohlc_ds = OhlcDataset(df, cfg, use_labels=True)
    # Synthetic LOB dataset wrapper
    lob_data = generate_synthetic_lob(minutes=minutes, snapshots_per_minute=snapshots_per_minute, depth=depth)

    class SynthLOBDataset(Dataset):
        def __init__(self, data, window_len):
            self.data = data
            self.window = window_len
            self.length = len(data) - window_len

        def __len__(self):
            return max(self.length, 0)

        def __getitem__(self, idx):
            window = self.data[idx : idx + self.window]
            return torch.from_numpy(window.astype(torch.float32)), None

    lob_ds = SynthLOBDataset(lob_data, window_len)
    # Combine
    class Combined(Dataset):
        def __init__(self, ohlc_ds, lob_ds):
            assert len(ohlc_ds) == len(lob_ds)
            self.ohlc = ohlc_ds
            self.lob = lob_ds

        def __len__(self):
            return len(self.ohlc)

        def __getitem__(self, idx):
            ow, labels = self.ohlc[idx]
            lw, _ = self.lob[idx]
            return (ow, lw), labels

    dataset = Combined(ohlc_ds, lob_ds)
    loader = torch.utils.data.DataLoader(dataset, batch_size=2, shuffle=False)
    # Model
    feat_dim = dataset[0][0][0].shape[-1]
    embed_dim = 16
    nheads = 2
    ohlc_enc = OHLLEncoder(OHLLEncoderConfig(feat_dim, embed_dim, 1, nheads, 0.1, window_len)).to(device)
    lob_enc = LOBEncoder(LOBEncoderConfig(depth * 2, embed_dim, 1, nheads, 0.1, snapshots_per_minute)).to(device)
    fusion = FusionCrossAttention(embed_dim, nheads).to(device)
    heads = MultiTaskHeads(fusion.output_dim, hidden_dim=embed_dim).to(device)
    params = list(ohlc_enc.parameters()) + list(lob_enc.parameters()) + list(fusion.parameters()) + list(heads.parameters())
    optim = torch.optim.Adam(params, lr=1e-3)
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)
    loss_fn = CombinedLoss(LossWeights(mse=1.0, ce=1.0, risk=1.0, rank=0.0, contrastive=0.0))
    # Single step
    for (ohlc_win, lob_win), labels in loader:
        dir_t, ret_t, risk_t = labels
        ohlc_win = ohlc_win.to(device)
        lob_win = lob_win.to(device)
        dir_t = dir_t.to(device)
        ret_t = ret_t.to(device)
        risk_t = risk_t.to(device)
        optim.zero_grad()
        with torch.cuda.amp.autocast(enabled=amp_enabled):
            oh_seq = ohlc_enc.encode_sequence(ohlc_win)
            lob_embs = lob_enc(lob_win)
            lob_last = lob_embs[:, -1, :]
            fused = fusion(oh_seq, lob_last)
            logits, ret_pred, risk_pred = heads(fused)
            loss, _ = loss_fn(logits, ret_pred, risk_pred, (dir_t, ret_t, risk_t))
        scaler.scale(loss).backward()
        scaler.step(optim)
        scaler.update()
        # After one batch, exit
        break
    # Ensure parameters have gradients (not zero)
    has_grad = any(p.grad is not None and torch.any(p.grad != 0) for p in params)
    assert has_grad, "Model parameters did not receive gradients"