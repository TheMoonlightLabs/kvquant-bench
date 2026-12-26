"""CLI benchmark runner for PRO-KV & AOD KV-cache quantization experiments."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import time
from typing import Any, Dict, List, Sequence, Tuple

from .methods import logits_fp64, run_method_logits
from .metrics import bootstrap_ci, evaluate_static_and_aod
from .quant import kv_storage_bytes
from .rope import apply_rope_seq, apply_rope_vec, precompute_freqs

METHODS = [
    "naive_post_rope",
    "post_rope_mean_sub",
    "pro_kv_prompt",
    "pro_kv_per_channel",
]


def generate_synthetic_kv(
    rng: random.Random,
    hist_len: int,
    append_len: int,
    head_dim: int,
    offset_scale: float,
    outlier_frac: float = 0.125,
) -> Tuple[List[float], List[List[float]], List[List[float]], List[List[float]], List[List[float]]]:
    """Generate realistic pre-RoPE K, V, and Q tensors with shared channel offsets."""
    n_outliers = max(2, int(head_dim * outlier_frac))
    # Persistent pre-RoPE channel offset (heavy-tailed on outlier channels)
    mu = []
    for c in range(head_dim):
        if c < n_outliers:
            mu.append(rng.gauss(0.0, offset_scale * 2.5))
        else:
            mu.append(rng.gauss(0.0, offset_scale * 0.5))

    def sample_keys(n: int) -> List[List[float]]:
        return [
            [mu[c] + rng.gauss(0.0, 1.0) for c in range(head_dim)]
            for _ in range(n)
        ]

    def sample_values(n: int) -> List[List[float]]:
        return [
            [rng.gauss(0.0, 1.0) for _ in range(head_dim)]
            for _ in range(n)
        ]

    query_pre = [rng.gauss(0.0, 1.0) for _ in range(head_dim)]
    hist_k = sample_keys(hist_len)
    hist_v = sample_values(hist_len)
    app_k = sample_keys(append_len)
    app_v = sample_values(append_len)
    return query_pre, hist_k, hist_v, app_k, app_v


def run_benchmark(
    seq_lens: Sequence[int] = (128, 512),
    bits_list: Sequence[int] = (2, 3, 4, 8),
    offset_scales: Sequence[float] = (0.0, 2.0, 6.0),
    head_dim: int = 64,
    append_len: int = 16,
    seeds: int = 8,
    base_seed: int = 202612,
    theta_base: float = 10000.0,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    max_pos = max(seq_lens) + append_len + 4
    cos_table, sin_table = precompute_freqs(head_dim, max_pos, theta_base=theta_base)
    inv_sqrt_d = 1.0 / math.sqrt(head_dim)

    records: List[Dict[str, Any]] = []
    for seq_len in seq_lens:
        for offset_scale in offset_scales:
            # Pre-generate seeded trials so all methods see identical data
            trials = []
            for s in range(seeds):
                rng = random.Random(base_seed + seq_len * 1000 + int(offset_scale * 100) * 10 + s)
                q_pre, hk_pre, hv, ak_pre, av = generate_synthetic_kv(
                    rng, seq_len, append_len, head_dim, offset_scale
                )
                q_rot = apply_rope_vec(q_pre, cos_table[seq_len + append_len], sin_table[seq_len + append_len])
                hk_rot = apply_rope_seq(hk_pre, cos_table, sin_table, start_pos=0)
                ak_rot = apply_rope_seq(ak_pre, cos_table, sin_table, start_pos=seq_len)
                h_logits_fp64 = logits_fp64(q_rot, hk_rot, inv_sqrt_d)
                a_logits_fp64 = logits_fp64(q_rot, ak_rot, inv_sqrt_d)
                trials.append((q_rot, hk_pre, hv, av, h_logits_fp64, a_logits_fp64))

            for bits in bits_list:
                _, comp_ratio = kv_storage_bytes(seq_len, head_dim, bits)
                for method in METHODS:
                    metric_lists: Dict[str, List[float]] = {
                        "static_mse": [],
                        "static_cos": [],
                        "static_kl": [],
                        "partition_mass_err": [],
                        "aod_cont_kl": [],
                        "aod_cont_mse": [],
                    }
                    for q_rot, hk_pre, hv, av, h_fp64, a_fp64 in trials:
                        h_quant = run_method_logits(
                            method=method,
                            query_rot=q_rot,
                            keys_pre_rope=hk_pre,
                            cos_table=cos_table,
                            sin_table=sin_table,
                            bits=bits,
                            symmetric=False,
                            start_pos=0,
                        )
                        res = evaluate_static_and_aod(
                            query=q_rot,
                            hist_logits_fp64=h_fp64,
                            hist_logits_quant=h_quant,
                            hist_values=hv,
                            appended_logits_fp64=a_fp64,
                            appended_values=av,
                        )
                        for k, v in res.items():
                            metric_lists[k].append(v)

                    summary_metrics = {}
                    for k, vals in metric_lists.items():
                        mean_v, lo_v, hi_v = bootstrap_ci(vals, n_resamples=400, seed=base_seed + bits)
                        summary_metrics[k] = {
                            "mean": round(mean_v, 6),
                            "ci95_low": round(lo_v, 6),
                            "ci95_high": round(hi_v, 6),
                        }

                    records.append({
                        "seq_len": seq_len,
                        "head_dim": head_dim,
                        "append_len": append_len,
                        "offset_scale": offset_scale,
                        "bits": bits,
                        "compression_vs_fp16": round(comp_ratio, 3),
                        "method": method,
                        "seeds": seeds,
                        "metrics": summary_metrics,
                    })

    elapsed_s = round(time.perf_counter() - t0, 3)
    payload: Dict[str, Any] = {
        "schema_version": "0.1.0",
        "references": [
            {"id": "arXiv:2612.19709v1", "title": "Your KV Cache Quantizer Forgot to Subtract the Mean: Pre-RoPE Offset Removal with PRO-KV"},
            {"id": "arXiv:2612.27765v1", "title": "Beyond Static Fidelity: Append-Observational Distortion for KV Cache Compression"},
        ],
        "config": {
            "seq_lens": list(seq_lens),
            "bits_list": list(bits_list),
            "offset_scales": list(offset_scales),
            "head_dim": head_dim,
            "append_len": append_len,
            "seeds": seeds,
            "base_seed": base_seed,
            "theta_base": theta_base,
        },
        "elapsed_s": elapsed_s,
        "records": records,
    }
    canonical = json.dumps(payload["records"], sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload["provenance_sha256"] = hashlib.sha256(canonical).hexdigest()
    return payload


def render_markdown_report(data: Dict[str, Any]) -> str:
    lines = [
        "# kvquant-bench Empirical Report: PRO-KV & AOD",
        "",
        f"- **Provenance SHA-256:** `{data['provenance_sha256']}`",
        f"- **Runtime:** {data['elapsed_s']}s (pure Python 3.11, zero external deps)",
        f"- **Config:** `head_dim={data['config']['head_dim']}`, `seeds={data['config']['seeds']}`, `append_len={data['config']['append_len']}`, `theta_base={data['config']['theta_base']}`",
        "",
        "## Key Slice: `seq_len=512`, `offset_scale=6.0` (Strong Pre-RoPE Channel Offset)",
        "",
        "| Bits | Method | Static KL (95% CI) | Partition Mass Err | AOD Cont. KL (95% CI) | Static Cos |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    for r in data["records"]:
        if r["seq_len"] == max(data["config"]["seq_lens"]) and r["offset_scale"] == max(data["config"]["offset_scales"]):
            m = r["metrics"]
            lines.append(
                f"| INT{r['bits']} | `{r['method']}` "
                f"| {m['static_kl']['mean']:.4f} [{m['static_kl']['ci95_low']:.4f}, {m['static_kl']['ci95_high']:.4f}] "
                f"| {m['partition_mass_err']['mean']:.4f} "
                f"| {m['aod_cont_kl']['mean']:.4f} [{m['aod_cont_kl']['ci95_low']:.4f}, {m['aod_cont_kl']['ci95_high']:.4f}] "
                f"| {m['static_cos']['mean']:.4f} |"
            )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PRO-KV & AOD reproducible KV-cache benchmark.")
    parser.add_argument("--out-dir", default="results", help="Output directory for JSON and Markdown report")
    parser.add_argument("--seeds", type=int, default=8, help="Number of random seeds per cell")
    parser.add_argument("--head-dim", type=int, default=64, help="Attention head dimension (even)")
    parser.add_argument("--theta-base", type=float, default=10000.0, help="RoPE theta base (e.g. 10000.0 or 500000.0 for Llama-3)")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    data = run_benchmark(seeds=args.seeds, head_dim=args.head_dim, theta_base=args.theta_base)
    json_path = os.path.join(args.out_dir, "benchmark_results.json")
    md_path = os.path.join(args.out_dir, "REPORT.md")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(render_markdown_report(data))
    print(f"Wrote {json_path} and {md_path} (sha256={data['provenance_sha256'][:16]}..., elapsed={data['elapsed_s']}s)")


if __name__ == "__main__":
    main()
