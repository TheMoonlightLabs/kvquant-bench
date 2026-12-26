# kvquant-bench

Reproducible, zero-dependency Python 3.11 empirical benchmark suite investigating two December 2026 frontier arXiv papers on LLM KV-cache quantization:

1. **PRO-KV** ([arXiv:2612.19709v1](https://arxiv.org/abs/2612.19709v1)) — *Your KV Cache Quantizer Forgot to Subtract the Mean: Pre-RoPE Offset Removal with PRO-KV* (Mohamed et al., 2026)
2. **AOD** ([arXiv:2612.27765v1](https://arxiv.org/abs/2612.27765v1)) — *Beyond Static Fidelity: Append-Observational Distortion for KV Cache Compression* (He & Yu, 2026)

## Key Empirical Findings (`seq_len=512`, `head_dim=64`, `offset_scale=6.0`, 8 seeds)

| Bits | Method | Static KL (95% CI) | Partition Mass Err | AOD Cont. KL | Static Cos |
|---:|---|---:|---:|---:|---:|
| INT2 | `naive_post_rope` | 6.2136 [3.7759, 8.9388] | 5.6529 | 6.2007 | 0.2360 |
| INT2 | `post_rope_mean_sub` | 4.6868 [3.5074, 5.9353] | 4.0736 | 4.6680 | 0.2391 |
| INT2 | `pro_kv_prompt` | **0.0681** [0.0616, 0.0745] | **0.1007** | **0.0678** | **0.9599** |
| INT3 | `naive_post_rope` | 1.2404 [0.9584, 1.5257] | 1.4450 | 1.2374 | 0.6019 |
| INT3 | `post_rope_mean_sub` | 1.2765 [0.9248, 1.6821] | 1.0028 | 1.2683 | 0.5888 |
| INT3 | `pro_kv_prompt` | **0.0189** [0.0155, 0.0230] | **0.0522** | **0.0187** | **0.9801** |
| INT4 | `naive_post_rope` | 0.2882 [0.1767, 0.3958] | 0.3445 | 0.2847 | 0.8356 |
| INT4 | `post_rope_mean_sub` | 0.3391 [0.2504, 0.4152] | 0.2305 | 0.3351 | 0.8013 |
| INT4 | `pro_kv_prompt` | **0.0038** [0.0027, 0.0052] | **0.0196** | **0.0037** | **0.9964** |

- **PRO-KV reproduces 65x–91x KL reduction** at INT2–INT4 under strong pre-RoPE channel offsets.
- **Post-RoPE mean subtraction degrades accuracy** below naive quantization at INT3 and INT4, reproducing PRO-KV's counterintuitive finding.
- **AOD partition-mass error** exposes historical logit-shift distortion that static attention MSE/KL cannot detect.

## Reproduce Locally

```bash
python3 -m unittest discover -s tests -v
python3 -m kvquant_bench.runner --out-dir results --seeds 8 --head-dim 64
```

Zero external packages required (pure Python 3.11 stdlib). Output JSON includes a canonical `provenance_sha256` hash for independent peer verification.

## License

MIT
