"""Optimizer setup with explicit exclusion of embeddings, biases, and norms from weight decay."""

from __future__ import annotations

import torch
from torch import nn


def make_adamw(
    model: nn.Module,
    lr: float = 1e-3,
    weight_decay: float = 0.01,
    betas: tuple[float, float] = (0.9, 0.98),
    fused: bool | None = None,
) -> torch.optim.AdamW:
    """Build AdamW decaying only 2D+ non-embedding weight matrices (never Embedding, Bias, or Norm)."""
    embed_param_ids = {id(p) for m in model.modules() if isinstance(m, nn.Embedding) for p in m.parameters()}
    norm_param_ids = {
        id(p)
        for m in model.modules()
        if isinstance(m, (nn.LayerNorm, nn.RMSNorm, nn.BatchNorm1d, nn.GroupNorm))
        for p in m.parameters()
    }
    no_decay_ids = embed_param_ids | norm_param_ids

    decay, plain = [], []
    seen: set[int] = set()
    for p in model.parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        if p.ndim >= 2 and id(p) not in no_decay_ids:
            decay.append(p)
        else:
            plain.append(p)

    groups = [
        {"params": decay, "weight_decay": weight_decay},
        {"params": plain, "weight_decay": 0.0},
    ]
    if fused is None:
        fused = bool(decay and decay[0].is_cuda)
    return torch.optim.AdamW(groups, lr=lr, betas=betas, fused=fused or None)
