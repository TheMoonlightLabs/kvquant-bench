"""KV-cache quantization methods: Naive Post-RoPE, Post-RoPE Mean-Sub, and PRO-KV."""

from __future__ import annotations

import math
from typing import List, Sequence

from .metrics import dot
from .quant import quantize_dequantize_per_channel, quantize_dequantize_per_token
from .rope import apply_rope_seq, apply_rope_vec


def compute_mean_vec(mat: Sequence[Sequence[float]]) -> List[float]:
    n = len(mat)
    if n == 0:
        return []
    dim = len(mat[0])
    acc = [0.0] * dim
    for row in mat:
        for i in range(dim):
            acc[i] += row[i]
    inv_n = 1.0 / n
    return [x * inv_n for x in acc]


def logits_fp64(
    query_rot: Sequence[float],
    keys_rot: Sequence[Sequence[float]],
    inv_sqrt_d: float,
) -> List[float]:
    return [dot(query_rot, k) * inv_sqrt_d for k in keys_rot]


def run_method_logits(
    method: str,
    query_rot: Sequence[float],
    keys_pre_rope: Sequence[Sequence[float]],
    cos_table: Sequence[Sequence[float]],
    sin_table: Sequence[Sequence[float]],
    bits: int,
    symmetric: bool = False,
    start_pos: int = 0,
) -> List[float]:
    """Compute quantized attention logits under the specified KV-cache method."""
    head_dim = len(query_rot)
    inv_sqrt_d = 1.0 / math.sqrt(head_dim)

    if method == "naive_post_rope":
        keys_rot = apply_rope_seq(keys_pre_rope, cos_table, sin_table, start_pos=start_pos)
        q_keys = quantize_dequantize_per_token(keys_rot, bits=bits, symmetric=symmetric)
        return logits_fp64(query_rot, q_keys, inv_sqrt_d)

    if method == "post_rope_mean_sub":
        # Subtract empirical mean AFTER RoPE, quantize residuals, add mean back
        keys_rot = apply_rope_seq(keys_pre_rope, cos_table, sin_table, start_pos=start_pos)
        mean_post = compute_mean_vec(keys_rot)
        centered = [
            [k[i] - mean_post[i] for i in range(head_dim)]
            for k in keys_rot
        ]
        q_centered = quantize_dequantize_per_token(centered, bits=bits, symmetric=symmetric)
        mean_logit = dot(query_rot, mean_post) * inv_sqrt_d
        return [dot(query_rot, qk) * inv_sqrt_d + mean_logit for qk in q_centered]

    if method in ("pro_kv_prompt", "pro_kv_per_channel"):
        # PRO-KV (arXiv:2612.19709v1):
        # 1. Estimate pre-RoPE mean mu from prompt keys
        # 2. Subtract mu BEFORE RoPE: k'_p = k_p - mu
        # 3. Apply RoPE & quantize R_p k'_p
        # 4. Exact logit reconstruction: q^T R_p k_p = q^T R_p k'_p + q^T R_p mu
        mu = compute_mean_vec(keys_pre_rope)
        centered_pre = [
            [k[i] - mu[i] for i in range(head_dim)]
            for k in keys_pre_rope
        ]
        centered_rot = apply_rope_seq(centered_pre, cos_table, sin_table, start_pos=start_pos)
        if method == "pro_kv_prompt":
            q_rot = quantize_dequantize_per_token(centered_rot, bits=bits, symmetric=symmetric)
        else:
            q_rot = quantize_dequantize_per_channel(centered_rot, bits=bits, symmetric=symmetric)

        logits = []
        for idx, qk in enumerate(q_rot):
            pos = start_pos + idx
            mu_rot = apply_rope_vec(mu, cos_table[pos], sin_table[pos])
            logits.append((dot(query_rot, qk) + dot(query_rot, mu_rot)) * inv_sqrt_d)
        return logits

    raise ValueError(f"Unknown method: {method}")
