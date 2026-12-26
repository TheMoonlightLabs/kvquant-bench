"""Exact Rotary Position Embedding (RoPE) in pure Python (zero dependencies)."""

from __future__ import annotations

import math
from typing import List, Sequence, Tuple


def precompute_freqs(
    head_dim: int,
    max_seq_len: int,
    theta_base: float = 10000.0,
) -> Tuple[List[List[float]], List[List[float]]]:
    """Precompute cos and sin tables of shape [max_seq_len][head_dim // 2]."""
    if head_dim <= 0 or head_dim % 2 != 0:
        raise ValueError(f"head_dim must be positive even integer, got {head_dim}")
    if max_seq_len <= 0:
        raise ValueError(f"max_seq_len must be positive, got {max_seq_len}")
    half = head_dim // 2
    inv_freqs = [1.0 / (theta_base ** (2.0 * i / head_dim)) for i in range(half)]
    cos_table: List[List[float]] = []
    sin_table: List[List[float]] = []
    for pos in range(max_seq_len):
        cos_row = [math.cos(pos * f) for f in inv_freqs]
        sin_row = [math.sin(pos * f) for f in inv_freqs]
        cos_table.append(cos_row)
        sin_table.append(sin_row)
    return cos_table, sin_table


def apply_rope_vec(
    vec: Sequence[float],
    cos_row: Sequence[float],
    sin_row: Sequence[float],
) -> List[float]:
    """Apply RoPE rotation to a single vector of length head_dim (pairwise)."""
    half = len(cos_row)
    out = [0.0] * (2 * half)
    for i in range(half):
        x0 = vec[2 * i]
        x1 = vec[2 * i + 1]
        c = cos_row[i]
        s = sin_row[i]
        out[2 * i] = x0 * c - x1 * s
        out[2 * i + 1] = x0 * s + x1 * c
    return out


def apply_rope_seq(
    seq: Sequence[Sequence[float]],
    cos_table: Sequence[Sequence[float]],
    sin_table: Sequence[Sequence[float]],
    start_pos: int = 0,
) -> List[List[float]]:
    """Apply RoPE to a sequence of vectors starting at position start_pos."""
    return [
        apply_rope_vec(vec, cos_table[start_pos + idx], sin_table[start_pos + idx])
        for idx, vec in enumerate(seq)
    ]
