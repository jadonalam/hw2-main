"""Rotary Position Embeddings — §6.

You implement: RoPE1D, RoPE2D.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class RoPE1D(nn.Module):
    """1D Rotary Position Embedding.

    For a vector x at position m, RoPE groups dimensions into d/2 pairs and
    rotates each pair (x_{2i}, x_{2i+1}) by angle m * theta_i, where
        theta_i = base ** (-2i / head_dim).

    Apply RoPE to queries and keys (not values) inside attention, before
    computing q @ k^T.

    Args:
        head_dim:    Dimensionality of each attention head. Must be even.
        max_seq_len: Maximum sequence length to precompute angles for.
        base:        Base of the geometric progression (typically 10_000).

    Forward:
        x:         (B, num_heads, T, head_dim)
        positions: (T,) integer tensor of token positions.
        returns:   (B, num_heads, T, head_dim) with RoPE applied.
    """

    def __init__(self, head_dim: int, max_seq_len: int, base: float = 10_000.0) -> None:
        super().__init__()
        assert head_dim % 2 == 0, "head_dim must be even for RoPE"
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.base = base

        inv_freq = base ** (-torch.arange(0, head_dim, 2).float() / head_dim)
        t = torch.arange(max_seq_len).float()
        freqs = torch.outer(t, inv_freq)
        self.register_buffer("cos_cached", freqs.cos(), persistent=False)
        self.register_buffer("sin_cached", freqs.sin(), persistent=False)

    def forward(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        positions = positions.to(device=x.device, dtype=torch.long)
        cos = self.cos_cached.to(device=x.device, dtype=x.dtype)[positions]
        sin = self.sin_cached.to(device=x.device, dtype=x.dtype)[positions]
        cos = cos.view(*((1,) * (x.ndim - 2)), positions.numel(), -1)
        sin = sin.view(*((1,) * (x.ndim - 2)), positions.numel(), -1)

        x_even = x[..., 0::2]
        x_odd = x[..., 1::2]
        x_rot_even = x_even * cos - x_odd * sin
        x_rot_odd = x_even * sin + x_odd * cos
        return torch.stack((x_rot_even, x_rot_odd), dim=-1).flatten(-2)


class RoPE2D(nn.Module):
    """2D Rotary Position Embedding for image patches.

    Splits head_dim in half. The first half rotates by the patch's x-coordinate
    using 1D RoPE; the second half rotates by the patch's y-coordinate. After
    rotation, dot products depend on the 2D *relative* offset between patches.

    Args:
        head_dim:  Must be divisible by 4 (since each half is split into
                   real/imaginary pairs).
        grid_size: Maximum grid side (patches per row).
        base:      Base of the geometric progression.

    Forward:
        x:        (B, num_heads, T, head_dim)
        x_coords: (T,) integer tensor of x positions on the grid.
        y_coords: (T,) integer tensor of y positions on the grid.
        returns:  (B, num_heads, T, head_dim) with 2D RoPE applied.
    """

    def __init__(self, head_dim: int, grid_size: int, base: float = 10_000.0) -> None:
        super().__init__()
        assert head_dim % 4 == 0, "head_dim must be divisible by 4 for 2D RoPE"
        self.head_dim = head_dim
        self.grid_size = grid_size
        self.base = base

        half_dim = head_dim // 2
        inv_freq = base ** (-torch.arange(0, half_dim, 2).float() / half_dim)
        coords = torch.arange(grid_size).float()
        freqs = torch.outer(coords, inv_freq)
        self.register_buffer("cos_x_cached", freqs.cos(), persistent=False)
        self.register_buffer("sin_x_cached", freqs.sin(), persistent=False)
        self.register_buffer("cos_y_cached", freqs.cos().clone(), persistent=False)
        self.register_buffer("sin_y_cached", freqs.sin().clone(), persistent=False)

    @staticmethod
    def _apply_rope(
        x: torch.Tensor,
        positions: torch.Tensor,
        cos_cached: torch.Tensor,
        sin_cached: torch.Tensor,
    ) -> torch.Tensor:
        positions = positions.to(device=x.device, dtype=torch.long)
        cos = cos_cached.to(device=x.device, dtype=x.dtype)[positions]
        sin = sin_cached.to(device=x.device, dtype=x.dtype)[positions]
        cos = cos.view(*((1,) * (x.ndim - 2)), positions.numel(), -1)
        sin = sin.view(*((1,) * (x.ndim - 2)), positions.numel(), -1)

        x_even = x[..., 0::2]
        x_odd = x[..., 1::2]
        x_rot_even = x_even * cos - x_odd * sin
        x_rot_odd = x_even * sin + x_odd * cos
        return torch.stack((x_rot_even, x_rot_odd), dim=-1).flatten(-2)

    def forward(
        self,
        x: torch.Tensor,
        x_coords: torch.Tensor,
        y_coords: torch.Tensor,
    ) -> torch.Tensor:
        x_part, y_part = x.split(self.head_dim // 2, dim=-1)
        x_rot = self._apply_rope(
            x_part,
            x_coords,
            self.cos_x_cached,
            self.sin_x_cached,
        )
        y_rot = self._apply_rope(
            y_part,
            y_coords,
            self.cos_y_cached,
            self.sin_y_cached,
        )
        return torch.cat((x_rot, y_rot), dim=-1)
