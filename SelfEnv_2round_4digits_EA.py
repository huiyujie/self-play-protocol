import copy
import time
import random
import numpy as np
import gym
from gym import Env, spaces
from enum import Enum

from ErrorAgent import parser_error_states, ErrorAgent
from reward import validate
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

class SelfEnv_2round_4digits_EA(Env):
    def __init__(self, players=3):
        super(SelfEnv_2round_4digits_EA, self).__init__()

        self.observation_space = spaces.Box(shape=(1,3), low=-1, high=1)

        # Each node can have 3 different actions
        self.action_space = spaces.Discrete(3)

        self.initial_states = [0] * players
        self.current_round = 1
        self.prev_action = [0] * players
        self.final_decision = [0] * players
        self.prev_states = None
        self.node_crash = -1

        self.players = players

        self.error_agent = ErrorAgent(players)

    # Return 1st states (consider random failure)
    '''
        Args:
            error_action: int
                use parser_error_states in ErrorAgent.py to parse error_action
                Then modify internal states
        Return: states, node_crash
            states: ['111','111','111'] or ['101(x)', 'x01', '101']
            node_crash: -1 or 0 
    '''
    def reset(self):
        self.node_crash = -1
        self.current_round = 1
        self.prev_action = [0] * self.players
        self.final_decision = [0] * self.players
        self.prev_states = None
        node_crash = -1
        self.initial_states = [0] * self.players
        random.seed(time.perf_counter())
        s = random.randint(0, 2**self.players - 1)
        states = list(construct_bits_string(s, self.players))
        error_action = self.error_agent.policy(''.join(states), 0.5)
        for i in range(len(self.initial_states)):
            self.initial_states[i] = int(states[i])


        ret_states = []
        error_states = parser_error_states(self.players, error_action)
        for i in range(self.players):
            ret_states.append(copy.copy(states))

        if error_states[0] != -1:
            node_crash = error_states[0]
            ret_states[node_crash].append('(x)')
            self.node_crash = node_crash
            alive_node_index = list(range(self.players))
            alive_node_index.remove(node_crash)
            for i in range(len(error_states[1:])):
                if error_states[i+1] == 0:
                    ret_states[alive_node_index[i]][node_crash] = 'x'
        ret_states = [''.join(i) for i in ret_states]
        return ret_states, node_crash

    def get_action_meanings(self):
        return {0: "Abort", 1: "Commit", 2: "X (node crash)"}

    """
        Args:
            action: array of action of each node. e.g., [0,1,1] means [abort, commit, commit]
                    'x': for crashed nodes
            states: states of each node. e.g., ["101(x)", "101", "x01"]
    """
    def step(self, action, states):
        done = False

        if self.current_round == 1:
            self.prev_states = states
            rewards = validate(self, action, states)
            if self.node_crash != -1: states[self.node_crash] = 'x' * self.players
            tmp_states = copy.deepcopy(states)
            for i in range(self.players):
                tmp_states[i] += str(action[i])
            next_state = [''.join(tmp_states)]
            for i in range(self.players - 1):
                next_state.append(next_state[0])
            if self.node_crash != -1: next_state[self.node_crash] += '(x)'
            self.current_round += 1
            self.prev_action = action

        elif self.current_round == 2:
            for i in range(self.players):
                if i == self.node_crash: continue
                if action[i] == Act.DoNothing.value: self.final_decision[i] = self.prev_action[i]
                else: self.final_decision[i] = action[i]
            rewards = validate(self, action, states)
            next_state = []
            done = True
            self.error_agent.step(rewards, self.node_crash, self.initial_states)
        return next_state, rewards, done, []

    def get_state(self) -> str:
        return ''.join([str(i) for i in self.states])

    def set_state(self, s):
        for i in range(len(self.initial_states)):
            self.initial_states[i] = s[i]

    def set_all(self, test: TestInput):
        self.initial_states = test.initial_states
        self.node_crash = test.node_crash
        return test.states