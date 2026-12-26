# kvquant-bench Empirical Report: PRO-KV & AOD (Llama-3 `theta_base=500000.0` Ablation)

- **Provenance SHA-256:** `8851e9ef93aa239ed71413f5bcc77c5d65c3db1e22b3794027c4d6d46a2b01d9`
- **Runtime:** 11.361s (pure Python 3.12, zero external deps)
- **Config:** `head_dim=64`, `seeds=8`, `append_len=16`, `theta_base=500000.0`

## Key Slice: `seq_len=512`, `offset_scale=6.0` (Strong Pre-RoPE Channel Offset)

| Bits | Method | Static KL (95% CI) | Partition Mass Err | AOD Cont. KL (95% CI) | Static Cos |
|---:|---|---:|---:|---:|---:|
| INT2 | `naive_post_rope` | 6.7380 [4.1626, 9.5867] | 5.9551 | 6.7268 [4.1588, 9.5723] | 0.3196 |
| INT2 | `post_rope_mean_sub` | 7.0016 [3.2570, 11.0670] | 5.3943 | 6.9903 [3.2535, 11.0553] | 0.3296 |
| INT2 | `pro_kv_prompt` | 0.0836 [0.0579, 0.1099] | 0.1482 | 0.0832 [0.0575, 0.1093] | 0.9399 |
| INT2 | `pro_kv_per_channel` | 0.1540 [0.0993, 0.2114] | 0.2670 | 0.1535 [0.0988, 0.2111] | 0.9206 |
| INT3 | `naive_post_rope` | 1.5544 [0.6962, 3.0176] | 1.4932 | 1.5514 [0.6920, 3.0150] | 0.5025 |
| INT3 | `post_rope_mean_sub` | 1.1596 [0.6603, 1.7000] | 1.4004 | 1.1575 [0.6585, 1.6992] | 0.6072 |
| INT3 | `pro_kv_prompt` | 0.0177 [0.0096, 0.0303] | 0.0553 | 0.0176 [0.0095, 0.0303] | 0.9838 |
| INT3 | `pro_kv_per_channel` | 0.0236 [0.0191, 0.0276] | 0.1096 | 0.0235 [0.0191, 0.0274] | 0.9909 |
| INT4 | `naive_post_rope` | 0.2710 [0.1996, 0.3442] | 0.2973 | 0.2701 [0.1987, 0.3440] | 0.8537 |
| INT4 | `post_rope_mean_sub` | 0.2610 [0.1756, 0.3665] | 0.2967 | 0.2602 [0.1745, 0.3661] | 0.8335 |
| INT4 | `pro_kv_prompt` | 0.0032 [0.0019, 0.0046] | 0.0285 | 0.0032 [0.0019, 0.0045] | 0.9976 |
| INT4 | `pro_kv_per_channel` | 0.0033 [0.0023, 0.0041] | 0.0289 | 0.0033 [0.0023, 0.0041] | 0.9986 |
| INT8 | `naive_post_rope` | 0.0010 [0.0005, 0.0013] | 0.0172 | 0.0010 [0.0005, 0.0013] | 0.9995 |
| INT8 | `post_rope_mean_sub` | 0.0011 [0.0007, 0.0017] | 0.0189 | 0.0011 [0.0007, 0.0017] | 0.9991 |
| INT8 | `pro_kv_prompt` | 0.0000 [0.0000, 0.0000] | 0.0018 | 0.0000 [0.0000, 0.0000] | 1.0000 |
| INT8 | `pro_kv_per_channel` | 0.0000 [0.0000, 0.0000] | 0.0020 | 0.0000 [0.0000, 0.0000] | 1.0000 |

## Key Findings vs Default `theta_base=10000.0`
- At `seq_len=512`, `offset_scale=6.0`, **INT2**, `pro_kv_prompt` cuts Static KL **80.6x** (`6.7380 -> 0.0836`) and AOD Continuation KL **80.8x** (`6.7268 -> 0.0832`), raising Static Cosine Similarity from `0.3196` to `0.9399`.
- At **INT3**, `pro_kv_prompt` cuts Static KL **87.8x** (`1.5544 -> 0.0177`). Slower RoPE rotation (`theta_base=500000`) lets `post_rope_mean_sub` partially recover low-frequency DC offset at INT3 (`1.5544 -> 1.1596`), yet `pro_kv_prompt` still outperforms it by **65.5x**.
- At **INT4**, `pro_kv_prompt` cuts Static KL **84.7x** (`0.2710 -> 0.0032`, Static Cos `0.9976`).
