import math
import string
from collections import defaultdict

from gym import Env, spaces
from enum import Enum
import numpy as np

from utils import construct_bits_string

'''
    players: number of players
    error_states: integer representation of error
'''
def parser_error_states(players, error_number: int) -> list:
    # Get number of combinations of alive nodes
    demod = 2 ** (players - 1)
    node_crash = math.floor(error_number / demod)

    if node_crash == players:
        # no crash
        return [-1] + [0] * (players - 1)
    is_get_messages = construct_bits_string(error_number % demod, players-1)
    ret = []
    ret.append(node_crash)
    for i in is_get_messages:
        ret.append(int(i))

    return ret


'''
    Error Agent to insert node crash before 1st round message exchange
'''
class ErrorAgent(Env):
    '''
        Self attributes:
            Q: maps initial states to actions
            initial states: "111", "101", "001", ...
            actions: node_crash  + pass to alive node 1(0/1) + pass to alive node 2(0/1) + ...
                e.g.: "201" means node 2 crashed and its state is not passed to node 0 and is passed to node 1
                action_space: number_of_nodes * (2 ** (number_of_nodes-1) + 1
                                last plus 1 means no failure situation
    '''
    def __init__(self, players=3):
        super(ErrorAgent, self).__init__()

        self.observation_space = spaces.Box(shape=(1,3), low=-1, high=1)


        self.action_space = spaces.Discrete(players * (2 ** (players-1)) + 1)

        self.players = players
        self.Q = defaultdict(lambda: np.random.randn(self.action_space.n))
        # keep track of <state, action> pair
        self.reward_sum = defaultdict(float)
        self.cnt = defaultdict(float)

        self.states = None
        self.action = -1

    '''
        Return an action based on the possibility array
        Args:
            observation: initial state. e.g., "111"
    '''
    def policy(self, observation, epsilon):
        A = np.ones(self.action_space.n, dtype=float) * epsilon / self.action_space.n
        best_action = np.argmax(self.Q[observation])
        A[best_action] += (1.0 - epsilon)
        action = np.random.choice(np.arange(len(A)), p=A)
        self.states = observation
        self.action = action
        return action


    def reset(self):
        print(f"reset is called")
        self.states = None

    '''
        Need to decide what reward be given to error agent's Q table 
        based on the rewards from player agent
        Args:
            rewards: a rewards array with length of number of players
    '''
    def step(self, rewards, node_crash, initial_states):
        if all(i >= 0 for i in rewards):
            reward = -100
        if any(i < 0 for i in rewards):
            reward = 100
        if initial_states == [1] * self.players and node_crash == -1:
            # print("see this situation")
            # print(rewards)
            if all(i <= 0 for i in rewards):
                reward = 100
        state = self.states
        sa_pair = (state, self.action)
        self.reward_sum[sa_pair] += reward
        self.cnt[sa_pair] += 1.0
        self.Q[state][self.action] = self.reward_sum[sa_pair] / self.cnt[sa_pair]

    def insert(self, state):
        pass

