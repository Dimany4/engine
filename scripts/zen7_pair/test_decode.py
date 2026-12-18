import unittest
from unittest.mock import patch

import decode


class Decode(unittest.TestCase):
    def test_actual_tokens_and_stalls(self):
        def fake(args, prompt, limit, salt):
            return (dict(generated=args.passes, visible_chunks=int(args.passes == 1)),)
        with patch.object(decode, "stream", side_effect=fake), patch.object(
                decode, "counters", side_effect=[{"pswpin": 4}, {"pswpin": 15}]):
            result = decode.batch(18987, 4, [1, 3], 48, 1)
        self.assertAlmostEqual(result["aggregate"] * result["wall_s"], 8)
        self.assertEqual(result["host_delta"], {"pswpin": 11})
        self.assertEqual(result["visible"], 2)

    def test_invalid_usage(self):
        with patch.object(decode, "stream", return_value=({"generated": 0},)):
            with self.assertRaises(ValueError):
                decode.batch(18987, 1, [1], 32, 0)
