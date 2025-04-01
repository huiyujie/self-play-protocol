import unittest
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../")))
from SM import StateMachine
from primary_backup.State import State as PBState


class TestSM(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sm = StateMachine("primary_backup")

    def test_set_initial(self):
        self.sm.set_initial(PBState.LocalZero.value)
        self.assertEqual(self.sm.get_cur_state(), PBState.LocalZero.value)

    def test_transit(self):
        self.sm.transit(PBState.DoNothing_One.value)
        self.assertEqual(self.sm.get_cur_state(), PBState.DoNothing_One.value)
        self.sm.transit(PBState.Zero.value)
        self.assertEqual(self.sm.final_decision, PBState.Zero.value)
        self.assertTrue(PBState.LocalZero.value in self.sm.get_transitions())
        self.assertTrue(PBState.DoNothing_One.value in self.sm.get_transitions())

    def test_step_backup(self):
        self.sm.step_back(1)
        self.assertEqual(self.sm.get_cur_state(), PBState.DoNothing_One.value)
        self.assertEqual(self.sm.final_decision, None)
        self.sm.step_back(1)
        self.assertEqual(self.sm.get_cur_state(), PBState.LocalZero.value)

    def test_reset(self):
        self.sm.reset()
        self.assertEqual(self.sm.get_cur_state(), None)
        self.assertEqual(len(self.sm.get_transitions()), 0)
        self.assertEqual(self.sm.final_decision, None)


if __name__ == "__main__":
    suite = unittest.TestSuite()
    suite.addTest(TestSM("test_set_initial"))
    suite.addTest(TestSM("test_transit"))
    suite.addTest(TestSM("test_step_backup"))
    suite.addTest(TestSM("test_reset"))

    runner = unittest.TextTestRunner(verbosity=2)
    runner.run(suite)
