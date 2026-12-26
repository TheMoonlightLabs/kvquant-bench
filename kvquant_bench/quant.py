"""Uniform symmetric & asymmetric KV-cache quantizers (INT2/INT3/INT4/INT8)."""

from __future__ import annotations

from typing import List, Sequence, Tuple


def quantize_dequantize_vec(
    vec: Sequence[float],
    bits: int,
    symmetric: bool = False,
) -> List[float]:
    """Per-token uniform quantization + dequantization of a single vector."""
    if bits not in (2, 3, 4, 8):
        raise ValueError(f"Unsupported bitwidth: {bits}")
    n = len(vec)
    if n == 0:
        return []
    if symmetric:
        qmax = (1 << (bits - 1)) - 1
        amax = max(abs(x) for x in vec)
        if amax == 0.0:
            return [0.0] * n
        scale = amax / qmax
        inv_scale = 1.0 / scale
        return [
            max(-qmax, min(qmax, round(x * inv_scale))) * scale
            for x in vec
        ]
    else:
        levels = (1 << bits) - 1
        vmin = min(vec)
        vmax = max(vec)
        span = vmax - vmin
        if span == 0.0:
            return [vmin] * n
        scale = span / levels
        inv_scale = 1.0 / scale
        return [
            vmin + max(0, min(levels, round((x - vmin) * inv_scale))) * scale
            for x in vec
        ]


def quantize_dequantize_per_token(
    mat: Sequence[Sequence[float]],
    bits: int,
    symmetric: bool = False,
) -> List[List[float]]:
    """Quantize each token vector independently."""
    return [quantize_dequantize_vec(row, bits=bits, symmetric=symmetric) for row in mat]


def quantize_dequantize_per_channel(
    mat: Sequence[Sequence[float]],
    bits: int,
    symmetric: bool = False,
) -> List[List[float]]:
    """Quantize each channel (column) across tokens independently."""
    if not mat:
        return []
    seq_len = len(mat)
    dim = len(mat[0])
    out = [[0.0] * dim for _ in range(seq_len)]
    for c in range(dim):
        col = [mat[t][c] for t in range(seq_len)]
        qcol = quantize_dequantize_vec(col, bits=bits, symmetric=symmetric)
        for t in range(seq_len):
            out[t][c] = qcol[t]
    return out


def kv_storage_bytes(seq_len: int, head_dim: int, bits: int, fp16_meta_per_group: int = 2) -> Tuple[int, float]:
    """Compute approximate byte footprint and compression ratio vs FP16."""
    fp16_bytes = seq_len * head_dim * 2
    payload_bytes = (seq_len * head_dim * bits + 7) // 8
    meta_bytes = seq_len * fp16_meta_per_group * 2  # scale + zero_point in FP16
    total = payload_bytes + meta_bytes
    ratio = fp16_bytes / total if total > 0 else 1.0
    return total, ratio
