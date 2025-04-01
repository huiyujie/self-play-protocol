from SM import StateMachine
from config import SUPPORT_PROTOCOLS

"""
Warpper that contain multiple state machines.
Each state machine belongs to one Environment
Before training, initialize this instance once and then 
each instance of AtomicCommitSMEnv should have the reference 
of this instance
"""


class MultiStateMachine:
    def __init__(self, players, protocol):
        if protocol not in SUPPORT_PROTOCOLS:
            raise Exception(f"Protocol {protocol} is not supported")
        self.sm_vector = [StateMachine(protocol) for i in range(players)]
        self.players = players

    def __getitem__(self, key):
        return self.sm_vector[key]

    def transit(self, idx, state):
        self.sm_vector[idx].transit(state)

    def get_cur_state(self, idx):
        return self.sm_vector[idx].get_cur_state()

    def get_transitions(self, idx):
        return self.sm_vector[idx].get_transitions()
    
    def step_back(self, steps):
        for sm in self.sm_vector:
            sm.step_back(steps)
