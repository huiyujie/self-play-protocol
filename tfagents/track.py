from tf_agents.environments import tf_py_environment
from tf_agents.trajectories import time_step as ts

from MultiSM import MultiStateMachine
from AtomicCommitSMEnv import AtomicCommitSMEnv
from collections import defaultdict

import numpy as np

input_3p = [
    # all commits
    [6, 6, 6],
    # abort
    [5, 6, 6],
    # all commits with lost
    [6, 6, 4],
    # do nothing
    [2, 2, 2],
    # do nothing with lost
    [2, 2, 4],
    [0, 2, 4],
    [0, 0, 0],
    [0, 0, 4],
    [1, 1, 1]
]

input_5p = [
    # all commits
    [6, 6, 6, 6, 6],
    # abort
    [5, 6, 6, 6, 6],
    # all commits with lost
    [6, 6, 4, 4, 6],
    [6, 6, 6, 6, 4],
    # do nothing
    [0, 0, 0, 2, 4],
    [2, 2, 2, 2, 2],
    # do nothing with lost
    [2, 2, 4, 4, 2],
    # commits with lost
    [0, 0, 0, 4, 4],
    [0, 0, 0, 0, 0],
    [1, 1, 1, 1, 1]
]

class Tracker:
    def __init__(self, players, agent):
        multi_sm = MultiStateMachine(players)
        self.py_env = AtomicCommitSMEnv(players, 0, multi_sm)
        self.tf_env = tf_py_environment.TFPyEnvironment(self.py_env)
        self.agent = agent
        self.policy = agent.policy
        self.players = players
        self.count = 0
        self.actions = [0] * 4
        self.rewards = [0] * 4
        self.all_next_states = defaultdict()

        if self.players == 3:
            self.input = input_3p
        elif self.players == 5:
            self.input = input_5p

    def track_state_distribution(self):
        this_function = "track state distribution"
        for state in self.input:
            self.py_env.states = state
            time_step = self.tf_env.reset()
            action_step = self.policy.action(time_step)
            print(self.agent._q_network(time_step.observation)[0].numpy())
            print(f"{state} ---> {int(action_step.action)}")

    def track_one_state(self, state):
        self.py_env.states = state
        time_step = self.tf_env.reset()
        print(f"policy: {self.agent._q_network(time_step.observation)[0].numpy()}")
        print(f"target: {self.agent._target_q_network(time_step.observation)[0].numpy()}")

    def parse_exp(self, exp):
        exp_np = exp.observation.numpy()
        print(exp_np[0][1])
        return
        # print(np.all(exp_np == [6,6,6], axis=(1,2)))
        # Get index of desired observations: all commits here
        index = np.where(np.all(exp_np == self.input[0], axis=(2)))
        # Get count
        self.count += len(index[0])
        # Get action
        actions = exp.action.numpy()[index]
        elements, counts = np.unique(actions, return_counts=True)
        for e, c in zip(elements, counts):
            self.actions[e] += c

        # Next states
        ns = exp_np[index[0], 1]
        # Count occurrence
        for n in ns:
            if str(n) in self.all_next_states:
                self.all_next_states[str(n)] += 1
            else:
                self.all_next_states[str(n)] = 1
        # Rewards
        rewards = exp.reward.numpy()[index[0], 0]

    def get_analysis(self):
        self.get_count()
        ret = sorted(self.all_next_states.items(), key=lambda kv: kv[1], reverse=True)
        print(f"next state occurrence: {ret}")
        self.all_next_states.clear()
        print(f"actions made: {self.actions}")
        self.actions = [0] * 4

    def get_count(self):
        print(f"Occurrence: {self.count}")
        self.count = 0
