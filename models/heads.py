"""Multi‑task heads for direction classification, return regression and risk regression."""

from __future__ import annotations

import torch
import torch.nn as nn


class MultiTaskHeads(nn.Module):
    """Predict direction, return and risk from a fused embedding."""

    def __init__(self, input_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.fc = nn.Linear(input_dim, hidden_dim)
        self.dropout = nn.Dropout(0.1)
        self.activation = nn.ReLU()
        self.classifier = nn.Linear(hidden_dim, 3)  # 3 classes: down, neutral, up
        self.return_head = nn.Linear(hidden_dim, 1)
        self.risk_head = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = self.activation(self.fc(x))
        z = self.dropout(z)
        logits = self.classifier(z)
        ret = self.return_head(z).squeeze(-1)
        risk = self.risk_head(z).squeeze(-1)
        return logits, ret, risk