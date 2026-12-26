import unittest
from kvquant_bench.throughput import estimate_kv_compression


class TestThroughput(unittest.TestCase):
    def test_int2_compression(self):
        sym = estimate_kv_compression(seq_len=8192, bits=2, group_size=128, symmetric=True)
        asym = estimate_kv_compression(seq_len=8192, bits=2, group_size=128, symmetric=False)
        self.assertGreater(sym["ratio_vs_fp32"], 14.0)
        self.assertGreater(sym["ratio_vs_fp16"], 7.0)
        self.assertGreater(sym["ratio_vs_fp16"], asym["ratio_vs_fp16"])

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            estimate_kv_compression(bits=5)
        with self.assertRaises(ValueError):
            estimate_kv_compression(seq_len=0)
        with self.assertRaises(ValueError):
            estimate_kv_compression(group_size=-1)


if __name__ == "__main__":
    unittest.main()
