"""1D Rotary Positional Embeddings (RoPE) — zero learnable parameters."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class RoPE(nn.Module):
    """Precomputed cos/sin cache for rotary positional embeddings on head dim ``d_head`` (even)."""

    def __init__(self, d_head: int, max_len: int = 1024, base: float = 10_000.0) -> None:
        super().__init__()
        if d_head % 2 != 0:
            raise ValueError(f"RoPE requires even d_head, got {d_head}")
        self.d_head = d_head
        self.base = base
        self.register_buffer("cos", torch.empty(0), persistent=False)
        self.register_buffer("sin", torch.empty(0), persistent=False)
        self._build_cache(max_len, device=torch.device("cpu"), dtype=torch.float32)

    def _build_cache(self, length: int, device: torch.device, dtype: torch.dtype) -> None:
        inv_freq = 1.0 / (self.base ** (torch.arange(0, self.d_head, 2, device=device, dtype=torch.float32) / self.d_head))
        pos = torch.arange(length, device=device, dtype=torch.float32)
        freqs = torch.outer(pos, inv_freq)  # [L, d_head // 2]
        self.cos = freqs.cos().to(dtype)
        self.sin = freqs.sin().to(dtype)

    def forward(self, x: Tensor, offset: int = 0) -> Tensor:
        """Apply RoPE to ``x`` of shape ``[B, H, L, d_head]`` starting at position ``offset``."""
        L = x.shape[-2]
        need = offset + L
        if self.cos.shape[0] < need or self.cos.device != x.device or self.cos.dtype != x.dtype:
            new_len = max(need, self.cos.shape[0] * 2) if self.cos.shape[0] < need else self.cos.shape[0]
            self._build_cache(new_len, x.device, x.dtype)
        cos = self.cos[offset:need][None, None]  # [1, 1, L, d/2]
        sin = self.sin[offset:need][None, None]
        x1, x2 = x[..., 0::2], x[..., 1::2]
        out1 = x1 * cos - x2 * sin
        out2 = x1 * sin + x2 * cos
        return torch.stack((out1, out2), dim=-1).flatten(-2)
