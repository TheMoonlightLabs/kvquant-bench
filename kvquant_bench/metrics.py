"""Attention fidelity, AOD (Append-Observational Distortion), and bootstrap CI metrics."""

from __future__ import annotations

import math
import random
from typing import Dict, List, Sequence, Tuple


def dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def logsumexp(xs: Sequence[float]) -> float:
    if not xs:
        return float("-inf")
    m = max(xs)
    return m + math.log(sum(math.exp(x - m) for x in xs))


def softmax(logits: Sequence[float]) -> List[float]:
    m = max(logits)
    exps = [math.exp(x - m) for x in logits]
    s = sum(exps)
    return [e / s for e in exps]


def attention_output(
    weights: Sequence[float],
    values: Sequence[Sequence[float]],
) -> List[float]:
    dim = len(values[0])
    out = [0.0] * dim
    for w, v in zip(weights, values):
        for i in range(dim):
            out[i] += w * v[i]
    return out


def mse(a: Sequence[float], b: Sequence[float]) -> float:
    return sum((x - y) ** 2 for x, y in zip(a, b)) / len(a)


def cosine_sim(a: Sequence[float], b: Sequence[float]) -> float:
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot(a, b) / (na * nb)


def kl_divergence(p: Sequence[float], q: Sequence[float], eps: float = 1e-12) -> float:
    """Compute D_KL(p || q) in nats with numerical floor eps."""
    total = 0.0
    for pi, qi in zip(p, q):
        if pi > eps:
            total += pi * math.log(pi / max(qi, eps))
    return max(0.0, total)


def evaluate_static_and_aod(
    query: Sequence[float],
    hist_logits_fp64: Sequence[float],
    hist_logits_quant: Sequence[float],
    hist_values: Sequence[Sequence[float]],
    appended_logits_fp64: Sequence[float],
    appended_values: Sequence[Sequence[float]],
) -> Dict[str, float]:
    """Evaluate both static attention fidelity and AOD continuation fidelity.

    AOD (arXiv:2612.27765) shows that historical partition-mass drift
    |log Z_hist^quant - log Z_hist^fp64| can be invisible to static attention
    output MSE (which is invariant to constant logit shifts), yet causes
    significant continuation KL divergence once new tokens are appended.
    """
    # 1. Static attention over historical KV cache
    p_static = softmax(hist_logits_fp64)
    q_static = softmax(hist_logits_quant)
    out_fp64 = attention_output(p_static, hist_values)
    out_quant = attention_output(q_static, hist_values)

    static_mse = mse(out_fp64, out_quant)
    static_cos = cosine_sim(out_fp64, out_quant)
    static_kl = kl_divergence(p_static, q_static)

    # 2. Historical partition-mass log-ratio error (key AOD diagnostic)
    log_z_fp64 = logsumexp(hist_logits_fp64)
    log_z_quant = logsumexp(hist_logits_quant)
    partition_mass_err = abs(log_z_quant - log_z_fp64)

    # 3. Continuation attention after appending new high-precision tokens
    cont_logits_fp64 = list(hist_logits_fp64) + list(appended_logits_fp64)
    cont_logits_quant = list(hist_logits_quant) + list(appended_logits_fp64)
    p_cont = softmax(cont_logits_fp64)
    q_cont = softmax(cont_logits_quant)
    all_values = list(hist_values) + list(appended_values)
    cont_out_fp64 = attention_output(p_cont, all_values)
    cont_out_quant = attention_output(q_cont, all_values)

    aod_cont_kl = kl_divergence(p_cont, q_cont)
    aod_cont_mse = mse(cont_out_fp64, cont_out_quant)

    return {
        "static_mse": static_mse,
        "static_cos": static_cos,
        "static_kl": static_kl,
        "partition_mass_err": partition_mass_err,
        "aod_cont_kl": aod_cont_kl,
        "aod_cont_mse": aod_cont_mse,
    }


def bootstrap_ci(
    values: Sequence[float],
    n_resamples: int = 500,
    alpha: float = 0.05,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Return (mean, ci_low, ci_high) via deterministic percentile bootstrap."""
    n = len(values)
    if n == 0:
        return (0.0, 0.0, 0.0)
    mean_val = sum(values) / n
    if n == 1:
        return (mean_val, mean_val, mean_val)
    rng = random.Random(seed)
    means = []
    for _ in range(n_resamples):
        sample_sum = 0.0
        for _ in range(n):
            sample_sum += values[rng.randrange(n)]
        means.append(sample_sum / n)
    means.sort()
    lo_idx = max(0, int((alpha / 2.0) * n_resamples))
    hi_idx = min(n_resamples - 1, int((1.0 - alpha / 2.0) * n_resamples))
    return (mean_val, means[lo_idx], means[hi_idx])
