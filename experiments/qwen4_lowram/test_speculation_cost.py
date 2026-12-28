import unittest

from .rounds import DEMAND, ROW
from .speculation_cost import budget


class CostTest(unittest.TestCase):
    def test_accepted_shared_and_rejected(self):
        sample = {
            "proposal": 1,
            "kept": 1,
            "expert_file_bytes": ROW,
            "expert_union_bytes": DEMAND + 3 * ROW,
            "kv_bytes": [12, 14],
            "kv_union_bytes": 16,
        }
        got = budget([sample, dict(sample, kept=2), dict(sample, proposal=None)])
        self.assertEqual(got["committed"], 4)
        self.assertEqual(got["rejected"], 1)
        self.assertEqual(got["avoidable_kv"], 4)
        self.assertEqual(got["expert_upper_bound"], ROW)
        self.assertEqual(got["read_bytes"], 3 * (16 + ROW))

    def test_cached_and_shared(self):
        got = budget(
            [
                {
                    "proposal": 0,
                    "kept": 1,
                    "expert_file_bytes": DEMAND,
                    "expert_union_bytes": DEMAND,
                    "kv_bytes": [10, 10],
                    "kv_union_bytes": 10,
                }
            ]
        )
        self.assertEqual(got["avoidable_kv"] + got["expert_upper_bound"], 0)
