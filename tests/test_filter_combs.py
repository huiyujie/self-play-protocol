import os
import sys
import unittest

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../")))

from filter_combs import filter_combs_by_initial_and_prefix_round, filter_combs_by_initial_states
from generate_combs import generate_all_combs


class TestFilterCombs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.players = 3
        cls.rounds = 3
        cls.initials = [0, 2**cls.players - 1]
        cls.all_combs = generate_all_combs(range(2**cls.players), cls.players, cls.rounds)

    def test_prefix_filter_excludes_late_crashes(self):
        max_failure_round = 0
        filtered = filter_combs_by_initial_and_prefix_round(self.initials, max_failure_round, self.all_combs)

        self.assertGreater(len(filtered), 0)
        for comb_id in filtered:
            comb = self.all_combs[comb_id]
            self.assertIn(comb.get_init(), self.initials)
            for round_idx in range(max_failure_round + 1, self.rounds):
                self.assertEqual(comb.get_crash_info(round_idx).crash, [])

    def test_prefix_filter_expands_monotonically(self):
        previous = set()
        for max_failure_round in range(self.rounds):
            current = set(filter_combs_by_initial_and_prefix_round(self.initials, max_failure_round, self.all_combs))
            self.assertTrue(previous.issubset(current))
            previous = current

        all_initial_filtered = set(filter_combs_by_initial_states(self.initials, self.all_combs))
        self.assertEqual(previous, all_initial_filtered)


if __name__ == "__main__":
    unittest.main()
