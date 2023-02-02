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

        # Doesn't make sense to use this? This algorithm can't
        # handle faults
        # self.node_crash = -1
        self.current_round = 0
        self.players = players
        self.model = model

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = "cpu"
        if model == "FC":
            self.net = SelfNetLinear(players, 3)
        elif model == "Conv":
            self.net = SelfNetConv2D(players, 3)
        self.net = self.net.to(device=self.device)

        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=0.001)
        self.loss_fn = torch.nn.SmoothL1Loss()

        self.batch_size = 64
        self.memory = deque(maxlen=100000)
        self.sync_every_iter = 1e2

    def reset(self):
        self.current_round = 0
        random.seed(time.perf_counter())
        rng = np.random.default_rng(seed=time.perf_counter_ns())

        # timestamps = np.random.permutation(self.players) * 100.0
        
        states = []
        state = [random.randrange(2) + 2 for _ in range(self.players+1)]
        for i in range(self.players):
            state_n = copy.deepcopy(state)
            state_n[0] = i + 4
            states.append(state_n)

        self.initial_states = states
        return states

    def set_states(self, initial_states):
        self.initial_states = initial_states


    """
        Args:
            action: array of action of each node. e.g., [0,1] means [DoNothing, ExecuteCriticalSection]
            states: states of each node. e.g. where the third node wants the CS

                    [
                        [0, 0, 1],
                        [0, 0, 1],
                        [0, 0, 1]
                    ]
    """
    def step(self, actions, states):
        done = False
        next_states = copy.deepcopy(states)
        rewards = validate(self, actions, states)

        for i in range(self.players):
            # Update if the node needed the CS and entered it
            # nothing up update here otherwise
            if actions[i] == Act.ExecuteCS.value:
                for j in range(self.players):
                    next_states[j][i+1] = Status.NoNeed.value
        
        if sum(actions) > 0 or all(e == Status.NoNeed.value for e in states[0][1:]):
            done = True

        return next_states, rewards, done, []


    def td_estimate(self, state, action, round):
        q_values = self.net(state, "online", round)
        current_Q = q_values[torch.arange(q_values.size(0)).unsqueeze(1), action]
        return current_Q

    @torch.no_grad()
    def td_target(self, reward, next_state, done, round, gamma=0.9):
        # next_state_Q = self.net(next_state, "online", round+1)
        # best_action_idx = torch.argmax(next_state_Q, axis=1).unsqueeze(1)
        # next_Q_values = self.net(next_state, "target", round+1)
        # next_Q = next_Q_values[torch.arange(next_Q_values.size(0)).unsqueeze(1), best_action_idx]
        return reward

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
        state = torch.tensor(state, device=self.device, dtype=torch.int)
        next_state = torch.tensor(next_state, device=self.device, dtype=torch.int)
        action = torch.tensor([action], device=self.device, dtype=torch.long)
        reward = torch.tensor([reward], device=self.device, dtype=torch.float)
        done = torch.tensor([done], device=self.device, dtype=torch.float)
        round = torch.tensor([round], device=self.device, dtype=torch.int)
        self.memory.append((state, next_state, action, reward, done, round,))

    def recall(self):
        if len(self.memory) < self.batch_size:
            batch = random.sample(self.memory, len(self.memory))
        else:
            batch = random.sample(self.memory, self.batch_size)
        # self.memory.pop()
        state, next_state, action, reward, done, round = map(torch.stack, zip(*batch))
        return state.squeeze(0), next_state.squeeze(0), action.squeeze(0), reward.squeeze(0), done.squeeze(0), round.squeeze(0)

    def learn(self, iters):
        if iters % self.sync_every_iter == 0:
            self.sync_Q_target()

        state, next_state, action, reward, done, round = self.recall()

        td_est = self.td_estimate(state, action, round)

        td_tgt = self.td_target(reward, next_state, done, round)

        loss = self.update_Q_online(td_est, td_tgt)

        return loss

    # pick an action using epsilon-greedy approcah
    def act(self, state, epsilon, round):
        if np.random.rand() < epsilon:
            action_idx = np.random.randint(self.action_space.n)
        else:
            state = torch.tensor(state, device=self.device, dtype=torch.int).unsqueeze(0)
            action_values = self.net(state, "online", round).squeeze(0)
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
        padded = np.zeros((self.players, self.players), dtype=float)
        padded[index] = state[index]
        return padded.flatten()

