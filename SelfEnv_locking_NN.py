import copy
import time
import random
from collections import deque

import numpy as np
import gym
import torch
from gym import Env, spaces
from enum import Enum

from SelfNet import SelfNetLinear, SelfNetConv2D
from reward_locking import validate, map_action_to_idx, Act, Status
from test_input import TestInput
from utils import construct_bits_string, construct_string_tenary

class SelfEnv_locking_NN(Env):
    def __init__(self, players=3, model="FC"):
        super(SelfEnv_locking_NN, self).__init__()

        # We do not use this
        self.observation_space = spaces.Box(shape=(3,1), low=0, high=2)

        # Each node can have 3 different actions
        # 1. Do Nothing - 0
        # 2. Executing in Critical Section (Acquire lock for a step) - 1
        self.action_space = spaces.Discrete(2)
        # Each node can also be in one of two states
        # 1. Not in the Critical Section - 0
        # 2. In the Critical Section - 1
        self.node_status = [0] * players
        # [timestamp, node #] for each player
        self.request_queue = [[0, i] for i in range(players)]
        self.num_finished = 0
        self.final_states = [0] * players

        # The previous actions don't matter much to the algorithm,
        # but inherently each node must exit the critical section
        # at some point, so need this to leave the round after it
        # entered
        self.prev_actions = [0] * players

        # Doesn't make sense to use this? This algorithm can't
        # handle faults
        # self.node_crash = -1

        self.players = players
        self.model = model

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if model == "FC":
            self.net = SelfNetLinear(players, 3)
        elif model == "Conv":
            self.net = SelfNetConv2D(players, 3)
        self.net = self.net.to(device=self.device)

        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=0.001)
        self.loss_fn = torch.nn.SmoothL1Loss()

        self.batch_size = 1
        self.memory = deque(maxlen=100000)
        self.sync_every_iter = 1e2

    def reset(self):
        self.node_status = [0] * self.players
        self.prev_actions = [0] * self.players
        self.num_finished = 0
        random.seed(time.perf_counter())
        rng = np.random.default_rng(seed=time.perf_counter_ns())

        # Create fake possible timestamps for each request
        # permute the indices then spread them out by multiplying
        # by 10
        timestamps = rng.permutation(self.players) * 10.0

        states = []
        for p in range(self.players):
            # Add 5 to the timestamps of all requests they came from other nodes
            # to communication latency. This doesn't change total ordering though.
            states.append(
                list(map(lambda x: x[1]+5 if x[0] != p else x[1], enumerate(timestamps)))
            )

        return states

    def set_states(self, initial_states):
        self.initial_states = initial_states


    """
        Args:
            action: array of action of each node. e.g., [0,1] means [DoNothing, ExecuteCriticalSection, DoNothing]
            states: states of each node. [timestamp, node number] e.g.

                    [
                        [20, 0]
                        [0, 1]
                        [10, 2]
                    ]
    """
    def step(self, actions, states):
        done = False

        next_states = copy.deepcopy(states)
        rewards = validate(self, actions, states)

        for i in range(self.players):
            if self.prev_actions[i] == 1:
                self.node_status[i] = 0
                next_states[i] = [-1.0]
                self.num_finished += 1
            elif actions[i] == 1:
                self.node_status[i] = 1.0
            # If action is DoNothing, don't update status

        if self.players <= self.num_finished:
            next_states = [0.0] * self.players # Should not be used in the future?
            done = True

        self.prev_actions = actions

        return next_states, rewards, done, []


    def td_estimate(self, state, action, round):
        # action is the action value, need to convert to action_index
        action = map_action_to_idx(action)
        q_values = self.net(state, model="online")
        current_Q = q_values[action]
        return current_Q

    @torch.no_grad()
    def td_target(self, reward, next_state, done, round, gamma=0.5):
        if len(next_state) == 1:
            return reward.float()

        next_state_Q = self.net(next_state, model="online")
        best_action_idx = torch.argmax(next_state_Q, axis=0)
        next_Q_values = self.net(next_state, model="target")
        next_Q = next_Q_values[best_action_idx]
        return (reward + (1 - done.float()) * gamma * next_Q).float()

    def update_Q_online(self, td_estimate, td_target):
        loss = self.loss_fn(td_estimate, td_target)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return loss.item()

    def sync_Q_target(self):
        self.net.target.load_state_dict(self.net.online.state_dict())

    def save(self, episodes, save_dir="checkpoints", ):
        save_path = (
            f"{save_dir}/selfenvnet_{self.players}_{self.model}_{int(episodes)}.chkpt"
        )
        torch.save(self.net.state_dict(), save_path,)
        print(f"selfenv_net saved to {save_path} at episode {episodes}")

    def load(self, filename, load_dir="checkpoints"):
        load_path = f"{load_dir}/{filename}"
        self.net.load_state_dict(torch.load(load_path))

    def cache(self, state, reward, next_state, action, done, round):
        state = torch.tensor(state, device=self.device, dtype=torch.float)
        next_state = torch.tensor(next_state, device=self.device, dtype=torch.float)
        action = torch.tensor([action], device=self.device, dtype=torch.float)
        reward = torch.tensor([reward], device=self.device, dtype=torch.float)
        done = torch.tensor([done], device=self.device, dtype=torch.float)
        round = torch.tensor([round], device=self.device, dtype=torch.int)
        self.memory.append((state, next_state, action, reward, done, round,))

    def recall(self):
        batch = [self.memory[-1]]
        self.memory.pop()
        state, next_state, action, reward, done, round = map(torch.stack, zip(*batch))
        return state.squeeze(0), next_state.squeeze(0), action.squeeze(0), reward.squeeze(0), done.squeeze(0), round.squeeze(0)

    def learn(self, iters):
        if iters % self.sync_every_iter == 0:
            print(f"{iters}")
            self.sync_Q_target()
        loss = 0
        l = len(self.memory)
        while len(self.memory) != 0:
            state, next_state, action, reward, done, round = self.recall()

            print(state)
            td_est = self.td_estimate(state, action, round)

            td_tgt = self.td_target(reward, next_state, done, round)[0]

            loss += self.update_Q_online(td_est, td_tgt)

        return loss / l

    # pick an action using epsilon-greedy approcah
    def act(self, state, epsilon):
        if np.random.rand() < epsilon:
            action_idx = np.random.randint(self.action_space.n)
        else:
            state = torch.tensor(state, device=self.device).float()
            action_values = self.net(state, model="online")
            action_idx = torch.argmax(action_values, axis=0).item()

        return action_idx


    '''
        Fill unneeded digits with 0
        state: input e.g., [1,-1,1,x,y]
                x: number of abort node
                y: number of lost messages
        index: 0 means the first node
        
        output: [1,-1,1,x,y,0, 0,0,0,0,0,0, 0,0,0,0,0,0]
    '''
    def pad_input_state(self, state, index):
        if len(state) != self.players+2:
            return state

        fill_value = 0.
        output = []
        for i in range(self.players):
            if i == index:
                output += state
                output += [float(Stat.Dummy.value)]
            else:
                output += [fill_value] * (self.players + 3)
        return output


