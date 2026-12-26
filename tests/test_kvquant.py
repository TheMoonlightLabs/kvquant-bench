"""Unit tests for kvquant_bench."""

import math
import random
import unittest

from kvquant_bench.methods import compute_mean_vec, logits_fp64, run_method_logits
from kvquant_bench.metrics import bootstrap_ci, evaluate_static_and_aod, kl_divergence, logsumexp, softmax
from kvquant_bench.quant import kv_storage_bytes, quantize_dequantize_vec
from kvquant_bench.rope import apply_rope_seq, apply_rope_vec, precompute_freqs
from kvquant_bench.runner import run_benchmark


class TestKVQuantBench(unittest.TestCase):
    def test_rope_preserves_l2_norm(self) -> None:
        cos_t, sin_t = precompute_freqs(16, 32)
        vec = [float(i - 7) * 0.3 for i in range(16)]
        norm_before = math.sqrt(sum(x * x for x in vec))
        rot = apply_rope_vec(vec, cos_t[17], sin_t[17])
        norm_after = math.sqrt(sum(x * x for x in rot))
        self.assertAlmostEqual(norm_before, norm_after, places=10)

    def test_quantize_bounds_and_zero(self) -> None:
        self.assertEqual(quantize_dequantize_vec([0.0, 0.0, 0.0], bits=4, symmetric=True), [0.0, 0.0, 0.0])
        self.assertEqual(quantize_dequantize_vec([3.5, 3.5, 3.5], bits=4, symmetric=False), [3.5, 3.5, 3.5])
        q8 = quantize_dequantize_vec([-1.0, 0.25, 0.75, 1.0], bits=8, symmetric=False)
        for a, b in zip([-1.0, 0.25, 0.75, 1.0], q8):
            self.assertLess(abs(a - b), 0.02)

    def test_pro_kv_beats_naive_under_large_pre_rope_offset(self) -> None:
        rng = random.Random(12345)
        head_dim = 32
        seq_len = 64
        cos_t, sin_t = precompute_freqs(head_dim, seq_len + 8)
        mu = [12.0 if c < 6 else 1.5 for c in range(head_dim)]
        keys_pre = [[mu[c] + rng.gauss(0.0, 1.0) for c in range(head_dim)] for _ in range(seq_len)]
        q_rot = apply_rope_vec([rng.gauss(0.0, 1.0) for _ in range(head_dim)], cos_t[seq_len], sin_t[seq_len])
        keys_rot = apply_rope_seq(keys_pre, cos_t, sin_t)
        inv_sqrt_d = 1.0 / math.sqrt(head_dim)
        fp64 = logits_fp64(q_rot, keys_rot, inv_sqrt_d)

        naive = run_method_logits("naive_post_rope", q_rot, keys_pre, cos_t, sin_t, bits=3)
        pro = run_method_logits("pro_kv_prompt", q_rot, keys_pre, cos_t, sin_t, bits=3)

        p_fp = softmax(fp64)
        kl_naive = kl_divergence(p_fp, softmax(naive))
        kl_pro = kl_divergence(p_fp, softmax(pro))
        self.assertLess(kl_pro, kl_naive)

    def test_aod_detects_constant_logit_shift_invisible_to_static_mse(self) -> None:
        # Constant +2.0 shift on historical logits leaves static softmax IDENTICAL,
        # but changes partition mass log Z by 2.0 and causes non-zero continuation KL!
        h_fp = [0.5, 1.0, -0.5, 0.2]
        h_shifted = [x + 2.0 for x in h_fp]
        hv = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [-1.0, 0.5]]
        a_fp = [1.5, 0.8]
        av = [[0.5, -0.5], [0.2, 0.9]]
        res = evaluate_static_and_aod([1.0, 0.0], h_fp, h_shifted, hv, a_fp, av)
        self.assertAlmostEqual(res["static_mse"], 0.0, places=12)
        self.assertAlmostEqual(res["static_kl"], 0.0, places=12)
        self.assertAlmostEqual(res["partition_mass_err"], 2.0, places=10)
        self.assertGreater(res["aod_cont_kl"], 0.1)

    def test_runner_determinism(self) -> None:
        r1 = run_benchmark(seq_lens=(32,), bits_list=(4,), offset_scales=(4.0,), head_dim=16, seeds=3)
        r2 = run_benchmark(seq_lens=(32,), bits_list=(4,), offset_scales=(4.0,), head_dim=16, seeds=3)
        self.assertEqual(r1["provenance_sha256"], r2["provenance_sha256"])
        self.assertEqual(len(r1["records"]), 4)

    def test_storage_and_bootstrap(self) -> None:
        b4, ratio4 = kv_storage_bytes(512, 64, 4)
        self.assertGreater(ratio4, 3.0)
        mean_v, lo_v, hi_v = bootstrap_ci([1.0, 2.0, 3.0, 4.0], n_resamples=200, seed=7)
        self.assertAlmostEqual(mean_v, 2.5, places=6)
        self.assertLessEqual(lo_v, mean_v)
        self.assertGreaterEqual(hi_v, mean_v)

    def test_llama3_theta_base_ablation_differs_from_default(self) -> None:
        r_default = run_benchmark(seq_lens=(32,), bits_list=(2,), offset_scales=(6.0,), head_dim=16, seeds=3, theta_base=10000.0)
        r_llama3 = run_benchmark(seq_lens=(32,), bits_list=(2,), offset_scales=(6.0,), head_dim=16, seeds=3, theta_base=500000.0)
        self.assertEqual(r_llama3["config"]["theta_base"], 500000.0)
        self.assertNotEqual(r_default["provenance_sha256"], r_llama3["provenance_sha256"])


if __name__ == "__main__":
    unittest.main()
