"""Loss functions for multi‑task training.

This module defines several loss components: cross‑entropy for
classification, mean squared error for regression tasks, an IC loss
(negative Spearman correlation) encouraging ranking consistency, and
contrastive InfoNCE loss for aligning modality embeddings.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class LossWeights:
    mse: float = 1.0
    ce: float = 1.0
    risk: float = 0.5
    rank: float = 0.1
    contrastive: float = 0.1


class CombinedLoss:
    """Compute total loss from multiple components."""

    def __init__(self, weights: LossWeights, label_smoothing: float = 0.0) -> None:
        self.weights = weights
        self.label_smoothing = label_smoothing
        self.ce_loss = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    def mse_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return F.mse_loss(pred, target)

    def ic_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Negative Spearman correlation as loss (higher correlation = lower loss)."""
        pred = pred - pred.mean()
        target = target - target.mean()
        cov = (pred * target).mean()
        std_pred = pred.std() + 1e-8
        std_target = target.std() + 1e-8
        corr = cov / (std_pred * std_target)
        return -corr

    def contrastive_loss(self, oh_emb: torch.Tensor, lob_emb: torch.Tensor, temperature: float = 0.07) -> torch.Tensor:
        """InfoNCE contrastive loss between OHLC and LOB embeddings.

        Both embeddings should be of shape (batch, dim).
        """
        batch = oh_emb.size(0)
        # Normalize embeddings
        oh_norm = F.normalize(oh_emb, dim=1)
        lob_norm = F.normalize(lob_emb, dim=1)
        logits = torch.matmul(oh_norm, lob_norm.t()) / temperature
        labels = torch.arange(batch, device=oh_emb.device)
        loss1 = F.cross_entropy(logits, labels)
        loss2 = F.cross_entropy(logits.t(), labels)
        return (loss1 + loss2) / 2

    def __call__(
        self,
        logits: torch.Tensor,
        return_pred: torch.Tensor,
        risk_pred: torch.Tensor,
        targets: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        oh_emb: Optional[torch.Tensor] = None,
        lob_emb: Optional[torch.Tensor] = None,
        temperature: float = 0.07,
    ) -> Tuple[torch.Tensor, dict]:
        """Compute total loss and return dictionary of components."""
        dir_target, return_target, risk_target = targets
        loss_ce = self.ce_loss(logits, dir_target)
        loss_mse = self.mse_loss(return_pred, return_target)
        loss_risk = self.mse_loss(risk_pred, risk_target)
        # Ranking / IC loss on return
        loss_rank = self.ic_loss(return_pred, return_target)
        # Contrastive
        if oh_emb is not None and lob_emb is not None and self.weights.contrastive > 0:
            loss_contrastive = self.contrastive_loss(oh_emb, lob_emb, temperature)
        else:
            loss_contrastive = torch.tensor(0.0, device=logits.device)
        total = (
            self.weights.ce * loss_ce
            + self.weights.mse * loss_mse
            + self.weights.risk * loss_risk
            + self.weights.rank * loss_rank
            + self.weights.contrastive * loss_contrastive
        )
        return total, {
            "ce": loss_ce.detach(),
            "mse": loss_mse.detach(),
            "risk": loss_risk.detach(),
            "rank": loss_rank.detach(),
            "contrastive": loss_contrastive.detach(),
            "total": total.detach(),
        }