import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../")))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))
import unittest

from StateActionTracker import StateActionStack
from fix_logic import (
    FixCandidates,
    find_similar_top_k,
    select_candidate_by_closest_diff,
    select_candidate_by_round_alive,
    select_candidate_to_fix,
    unfix,
)


class TestFixLogic(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dfs_tracker = StateActionStack()
        cls.dfs_tracker.push_state([0, 5, 5, 5], {0, 1})
        cls.dfs_tracker.set_fixing_action([0, 5, 5, 5], 0)
        cls.dfs_tracker.push_state([0, 4, 4, 4], {0, 1})
        cls.dfs_tracker.set_fixing_action([0, 4, 4, 4], 1)

    def test_find_closest_valid_pair(self):
        valid_probs = [0.1, 0.1, 0.45, 0.42]
        self.assertEqual(find_similar_top_k(valid_probs, 0.2, 0.1, 0.1), ((2, 0.45), (3, 0.42)))
        probs = [0.25, 0.22, 0.23, 0.24]
        groups = find_similar_top_k(probs, 0.2, 0.1, 0.1)
        self.assertEqual(groups, ((0, 0.25), (3, 0.24), (2, 0.23), (1, 0.22)))

    def test_find_closest_valid_pair_no_group(self):
        valid_probs = [0.5, 0.1, 0.1, 0.2]
        self.assertEqual(find_similar_top_k(valid_probs, 0.2, 0.1, 0.1), None)

    def test_is_fixing(self):
        self.assertEqual(self.dfs_tracker.get_fixing_action([0, 5, 5, 5]), 0)
        self.assertEqual(self.dfs_tracker.get_fixing_action([0, 4, 4, 4]), 1)
        self.assertTrue(self.dfs_tracker.is_fixed([0, 5, 5, 5]))
        self.assertTrue(self.dfs_tracker.is_fixed([0, 4, 4, 4]))

    def test_unfix(self):
        unfix(
            1, self.dfs_tracker, 2, [[[0, 5, 5, 5], [0, 4, 4, 4]]], [-1, -1], [[0, 1]], -1
        )  # Unfix [0, 4, 4, 4] becuase it is added latest and switch to action 0 from 1
        self.assertEqual(self.dfs_tracker.get_fixing_action([0, 4, 4, 4]), 0)
        self.assertEqual(self.dfs_tracker.get_fixing_action([0, 5, 5, 5]), 0)  # [0, 5, 5, 5] should be the same

    def test_select_candidate_by_round_alive(self):
        dfs_tracker = StateActionStack()
        candidates = [
            FixCandidates([0, 1, 1], [0, 1], round=0, alive_nodes=2, setting_id=10, probability_diff=0.01),
            FixCandidates([2, 2, 2], [2, 3], round=2, alive_nodes=2, setting_id=20, probability_diff=0.05),
            FixCandidates([2, 3, 3], [1, 3], round=2, alive_nodes=3, setting_id=30, probability_diff=0.08),
        ]

        self.assertTrue(select_candidate_by_round_alive(candidates, dfs_tracker))
        self.assertEqual(dfs_tracker.get_fixing_action([2, 3, 3]), 1)

    def test_select_candidate_by_closest_diff(self):
        dfs_tracker = StateActionStack()
        candidates = [
            FixCandidates([2, 2, 2], [2, 3], round=2, alive_nodes=2, setting_id=20, probability_diff=0.05),
            FixCandidates([0, 1, 1], [0, 1], round=0, alive_nodes=2, setting_id=10, probability_diff=0.01),
        ]

        self.assertTrue(select_candidate_by_closest_diff(candidates, dfs_tracker))
        self.assertEqual(dfs_tracker.get_fixing_action([0, 1, 1]), 0)

    def test_select_candidate_to_fix_uses_closest_diff(self):
        dfs_tracker = StateActionStack()
        candidates = [
            FixCandidates([2, 2, 2], [2, 3], round=2, alive_nodes=2, setting_id=20, probability_diff=0.05),
            FixCandidates([0, 1, 1], [0, 1], round=0, alive_nodes=2, setting_id=10, probability_diff=0.01),
        ]

        self.assertTrue(select_candidate_to_fix(candidates, dfs_tracker))
        self.assertEqual(dfs_tracker.get_fixing_action([0, 1, 1]), 0)

    def test_select_candidate_to_fix_only_attempts_first_candidate(self):
        dfs_tracker = StateActionStack()
        dfs_tracker.push_state([0, 1, 1], {0, 1})
        candidates = [
            FixCandidates([0, 1, 1], [0, 1], round=0, alive_nodes=2, setting_id=10, probability_diff=0.01),
            FixCandidates([2, 2, 2], [2, 3], round=2, alive_nodes=2, setting_id=20, probability_diff=0.05),
        ]

        self.assertFalse(select_candidate_to_fix(candidates, dfs_tracker))
        self.assertIsNone(dfs_tracker.get_fixing_action([2, 2, 2]))


if __name__ == "__main__":
    suite = unittest.TestSuite()
    suite.addTest(TestFixLogic("test_find_closest_valid_pair"))
    suite.addTest(TestFixLogic("test_find_closest_valid_pair_no_group"))
    suite.addTest(TestFixLogic("test_is_fixing"))
    suite.addTest(TestFixLogic("test_unfix"))
    suite.addTest(TestFixLogic("test_select_candidate_by_round_alive"))
    suite.addTest(TestFixLogic("test_select_candidate_by_closest_diff"))
    suite.addTest(TestFixLogic("test_select_candidate_to_fix_uses_closest_diff"))
    suite.addTest(TestFixLogic("test_select_candidate_to_fix_only_attempts_first_candidate"))
    runner = unittest.TextTestRunner()
    runner.run(suite)
