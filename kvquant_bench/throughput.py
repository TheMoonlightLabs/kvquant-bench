"""Lightweight INT2/INT4 KV-cache memory & throughput estimator."""

import time


def estimate_kv_compression(seq_len: int = 8192, bits: int = 2, group_size: int = 128) -> dict:
    """Estimate memory savings vs FP32/FP16 including group-scale overhead."""
    if bits not in (2, 3, 4, 8):
        raise ValueError(f"Unsupported bit-width: {bits}")
    t0 = time.perf_counter()
    # FP32 = 32 bits/elem, FP16 = 16 bits/elem
    # Quantized = bits + (16 / group_size) for FP16 scale per group
    effective_bits = bits + (16.0 / group_size)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "seq_len": seq_len,
        "bits": bits,
        "group_size": group_size,
        "effective_bits": round(effective_bits, 4),
        "ratio_vs_fp32": round(32.0 / effective_bits, 2),
        "ratio_vs_fp16": round(16.0 / effective_bits, 2),
        "elapsed_ms": round(elapsed_ms, 4),
    }
