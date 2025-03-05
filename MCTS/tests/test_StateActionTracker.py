import unittest

from StateActionTracker import StateActionStack

class TestStateActionTrack(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dfs_tracker = StateActionStack()

    def test_push_state(self):
        state = [0, 2, 6, 4, 5, 2, 5]
        actions = {0, 1, 2, 3}
        self.dfs_tracker.push_state(state, actions)
        self.assertIn(str(state), self.dfs_tracker.stack)
        self.assertEqual(self.dfs_tracker.unexplored[str(state)], actions)

    def test_set_fixing_action(self):
        self.dfs_tracker.set_fixing_action([0, 2, 6, 4, 5, 2, 5], 0)
        self.assertEqual(self.dfs_tracker.get_fixing_action([0, 2, 6, 4, 5, 2, 5]), 0)
        self.dfs_tracker.print_stack_info()