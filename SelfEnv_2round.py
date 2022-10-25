import copy
import time
import random
import numpy as np
import gym
from gym import Env, spaces
from enum import Enum

from test_input import TestInput
from utils import construct_bits_string, construct_string_tenary

class Act(Enum):
    Abort = 0
    Commit = 1
    DoNothing = 2

class Stat(Enum):
    Abort = 0
    Commit = 1
    Crash = 2

class SelfEnv_2round(Env):
    def __init__(self):
        super(SelfEnv_2round, self).__init__()

        self.observation_space = spaces.Box(shape=(1,3), low=-1, high=1)

        # Each node can have 3 different actions
        self.action_space = spaces.Discrete(3)

        self.initial_states = [0] * 3
        self.current_round = 1
        self.prev_action = [0] * 3
        self.node_crash = -1

    # Return 1st states (consider random failure)
    def reset(self):
        self.node_crash = -1
        self.current_round = 1
        self.prev_action = [0] * 3
        node_crash = -1
        self.initial_states = [0] * 3
        random.seed(time.perf_counter())
        s = random.randint(0, 7)
        states = list(construct_bits_string(s))
        for i in range(len(self.initial_states)):
            self.initial_states[i] = int(states[i])
        ret_states = []
        for i in range(3):
            ret_states.append(copy.copy(states))
        if random.random() < 0.7:
            node_crash = random.randint(0,2)
            ret_states[node_crash].append('(x)')
            self.node_crash = node_crash
            for i in range(3):
                if i != node_crash:
                    a = random.random()
                    if a < 0.5:
                        ret_states[i][node_crash] = 'x'
        ret_states = [''.join(i) for i in ret_states]
        return ret_states, node_crash

    def get_action_meanings(self):
        return {0: "Abort", 1: "Commit", 2: "X (node crash)"}

    """
        Args:
            action: array of action of each node. e.g., [0,1,1] means [abort, commit, commit]
            states: states of each node. e.g., ["222", "101", "101"]
    """
    def step(self, action, states):
        done = False

        if self.current_round == 1:
            rewards = self.validate(action, states)
            if self.node_crash != -1: states[self.node_crash] = 'xxx'
            next_state = [''.join(states)]
            next_state.append(next_state[0])
            next_state.append(next_state[0])
            if self.node_crash != -1: next_state[self.node_crash] += '(x)'
            self.current_round += 1
            self.prev_action = action
            #TODO: done=True if no crash?
        elif self.current_round == 2:
            rewards = self.validate(action, states)
            next_state = []
            done = True

        return next_state, rewards, done, []


    def validate(self, actions, states):
        states_list = [list(i) for i in states]
        # states_int = [[int(i) for i in j] for j in states_list]
        rewards = [0] * 3
        # if self.current_round == 1:
        #     for i in range(3):
        #         if i == self.node_crash:
        #             continue
        #         if self.node_crash != -1 and self.prev_action[i] == Act.Abort.value:
        #             rewards[i] = max(rewards[i], 30)

        # Rules for the 2nd round
        if self.current_round == 2:
            for i in range(3):
                if i == self.node_crash:
                    continue
                if self.node_crash != -1 and actions[i] == Act.Abort.value:
                    rewards[i] = max(rewards[i], 50)

                if self.node_crash != -1 and self.prev_action[i] == Act.Abort.value:
                    rewards[i] = max(rewards[i], 50)

                # Cannot change action from commit->abort
                if self.prev_action[i] == Act.Commit.value and actions[i] == Act.Abort.value:
                    rewards[i] = -100
                    continue
                # Cannot change action from abort->commit
                if self.prev_action[i] == Act.Abort.value and actions[i] == Act.Commit.value:
                    rewards[i] = -100
                    continue

                # if all initial states are Commit
                if sum(self.initial_states) == 3:
                    if actions[i] == Act.Commit.value or self.prev_action[i] == Act.Commit.value:
                        rewards[i] = max(rewards[i], 50)

                    # if actions[i] == Act.Abort.value and self.node_crash != -1:
                    #     rewards[i] += 1

                # if you see Abort in initial, then should not commit
                if Stat.Abort.value in self.initial_states:
                    if actions[i] == Act.Commit.value or self.prev_action[i] == Act.Commit.value:
                        rewards[i] = -100
                        continue
                    if actions[i] == Act.Abort.value or self.prev_action[i] == Act.Abort.value:
                        rewards[i] = max(rewards[i], 50)

                if self.prev_action[i] == Act.DoNothing.value and actions[i] == Act.DoNothing.value:
                    rewards[i] = -50
                    continue


        return rewards

    def get_state(self) -> str:
        return ''.join([str(i) for i in self.states])

    def set_state(self, s):
        for i in range(len(self.initial_states)):
            self.initial_states[i] = s[i]

    def set_all(self, test: TestInput):
        self.initial_states = test.initial_states
        self.node_crash = test.node_crash
        return test.states