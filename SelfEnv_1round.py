import time
import random
import numpy as np
import gym
from gym import Env, spaces

from utils import construct_bits_string


class SelfEnv_1round(Env):
    def __init__(self):
        super(SelfEnv_1round, self).__init__()

        self.observation_space = spaces.Box(shape=(1,3), low=-1, high=1)

        self.action_space = spaces.Discrete(8)

        self.states = [0] * 3


    def reset(self):
        random.seed(time.perf_counter())
        s = random.randint(0, 7)
        states = construct_bits_string(s)
        for i in range(len(self.states)):
            self.states[i] = int(states[i])
        return ''.join(states)

    def get_action_meanings(self):
        return {0: "Abort", 1: "Commit", 2: "X (node crash)"}

    def parse_action(self, action):
        pass

    def step(self, action):
        done = False
        reward = 1 if self.validate(action) else -10
        done = True

        return [], reward, done, []


    def validate(self, action):
        # if see Abort, then abort
        actions = [int(i) for i in construct_bits_string(action)]

        if 0 in self.states:
            if 1 in actions:
                return False
            else:
                return True

        # if all Commit, then commit
        if sum(self.states) == 3:
            if sum(actions) == 3:
                return True
            else:
                return False

    def get_state(self) -> str:
        return ''.join([str(i) for i in self.states])

    def set_state(self, s):
        states = construct_bits_string(s)
        for i in range(len(self.states)):
            self.states[i] = int(states[i])



