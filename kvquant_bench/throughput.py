"""Lightweight INT2/INT4 KV-cache memory & compression estimator."""


def estimate_kv_compression(
    seq_len: int = 8192,
    bits: int = 2,
    group_size: int = 128,
    symmetric: bool = True,
) -> dict:
    """Estimate memory savings vs FP32/FP16 including group-scale/zero-point overhead."""
    if bits not in (2, 3, 4, 8):
        raise ValueError(f"Unsupported bit-width: {bits}")
    if seq_len <= 0:
        raise ValueError(f"seq_len must be positive, got {seq_len}")
    if group_size <= 0:
        raise ValueError(f"group_size must be positive, got {group_size}")

    # Symmetric: FP16 scale (16 bits/group); Asymmetric: FP16 scale + zero-point (32 bits/group)
    meta_bits = 16.0 if symmetric else 32.0
    effective_bits = bits + (meta_bits / group_size)
    return {
        "seq_len": seq_len,
        "bits": bits,
        "group_size": group_size,
        "symmetric": symmetric,
        "effective_bits": round(effective_bits, 4),
        "ratio_vs_fp32": round(32.0 / effective_bits, 2),
        "ratio_vs_fp16": round(16.0 / effective_bits, 2),
    }
