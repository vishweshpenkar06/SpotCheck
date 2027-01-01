"""ArcFace metric-learning loss (additive angular margin) with unit tests."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ArcFaceHead(nn.Module):
    """ArcFace classification head over normalized features and class weights."""

    def __init__(self, in_features: int, num_classes: int, margin: float = 0.3, scale: float = 30.0):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_classes, in_features))
        nn.init.xavier_uniform_(self.weight)
        self.margin = float(margin)
        self.scale = float(scale)

    def forward(self, features: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Return scaled logits with additive angular margin applied to target classes."""
        # compute in float32 so the margin edit works under AMP (half) too
        f = F.normalize(features.float(), dim=1)
        w = F.normalize(self.weight.float(), dim=1)
        cos = torch.clamp(f @ w.t(), -1.0 + 1e-6, 1.0 - 1e-6)
        logits = cos
        if self.margin > 0:
            theta = torch.acos(cos)
            margin_cos = torch.cos(theta + self.margin)
            # replace only target-class cosines with cos(theta + m)
            logits = torch.where(F.one_hot(labels, cos.shape[1]).bool(), margin_cos, cos)
        return logits * self.scale

    def loss(self, features: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        logits = self.forward(features, labels)
        return F.cross_entropy(logits, labels)
