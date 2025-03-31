import unittest

from model import AlphaNet

class TestFixLogic(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        players = 3
        cls.model = AlphaNet(players * 2 + 1, 4)

    def test_unfix(self):
        s1 = [0, 2, 6, 4, 5, 2, 5]
        s2 = [2, 2, 6, 4, 5, 2, 5]
        # setting order matters since unfix() will unfix the latest
        self.model.set_simulation_result(s2, 0)
        self.model.set_simulation_result(s1, 1)

        self.assertEqual(self.mcst.get_simulation_result[s1], None)
        self.assertEqual(self.mcst.get_simulation_result[s2], 0)
