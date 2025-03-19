import unittest
from MultiSM import MultiStateMachine
from generate_combs import generate_all_combs
from atomic_commit.AtomicCommit import AtomicCommitEnv
from atomic_commit.State import State
from atomic_commit.AtomicCommit import reset_envs, step_envs

class TestAtomicCommit(unittest.TestCase):
    def setUpClass(cls):
        cls.players = 3
        multi_sm = MultiStateMachine(cls.players, "atomic_commit")
        cls.envs = [
            AtomicCommitEnv(cls.players, i, 2, multi_sm, is_training=True)
            for i in range(cls.players)
        ]
        all_combs = generate_all_combs(players=3, num_round=2)
        '''
        initial: 5 [6, 5, 6]
        round: 1, crash: [2], alive: [0, 1], receive: ((0,), (1,)) 
        [0, 6, 7, 5, 7, 4, 7]
        [1, 6, 7, 5, 7, 6, 7] -> x
        round: 2, crash: [0], alive: [1], receive: ((0,),)
        [1, 4, 6, x, 5, 4, 6]
        '''
        cls.setting = all_combs[556]
