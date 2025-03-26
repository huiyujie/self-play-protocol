import unittest

from StateActionTracker import StateActionStack
from fix_logic import find_closest_valid_pair, unfix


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
        min_diff, max_diff = 0.3, 0.1
        self.assertEqual(find_closest_valid_pair(valid_probs, min_diff, max_diff), ((2, 0.45), (3, 0.42)))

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
