import unittest
from kvquant_bench.throughput import estimate_kv_compression


class TestThroughput(unittest.TestCase):
    def test_int2_compression(self):
        res = estimate_kv_compression(seq_len=8192, bits=2, group_size=128)
        self.assertGreater(res["ratio_vs_fp32"], 14.0)
        self.assertGreater(res["ratio_vs_fp16"], 7.0)

    def test_invalid_bits(self):
        with self.assertRaises(ValueError):
            estimate_kv_compression(bits=5)


if __name__ == "__main__":
    unittest.main()
