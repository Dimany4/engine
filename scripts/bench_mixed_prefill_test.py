import unittest

from bench_mixed_prefill import overlap


class MixedPrefillTest(unittest.TestCase):
    def test_includes_gap_crossing_entire_prefill(self):
        short = {"_first": 10, "chunk_times_s": [2, 3, 43, 100], "completion_tokens": 4}
        long = {"_first": 50, "ttft_s": 38, "prompt_tokens": 16424}
        result = overlap(short, long)
        self.assertEqual(result["short_max_gap_s"], 40)
        self.assertEqual(result["short_chunks_during_prefill"], 0)

    def test_no_overlap_cannot_pass(self):
        short = {"_first": 10, "chunk_times_s": [2, 3]}
        long = {"_first": 50, "ttft_s": 12}
        with self.assertRaises(RuntimeError):
            overlap(short, long)


if __name__ == "__main__":
    unittest.main()
