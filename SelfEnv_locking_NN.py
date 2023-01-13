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
from reward import validate, map_action_to_idx, Act, Stat
from test_input import TestInput
from utils import construct_bits_string, construct_string_tenary

class SelfEnv_locking_NN(Env):
    def __init__(self, players=3, model="FC"):
        super(SelfEnv_locking_NN, self).__init__()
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
        for i in range(len(self.initial_states)):
            if int(states[i]) == 0:
                # abort
                self.initial_states[i] = float(Stat.Abort.value)
            if int(states[i]) == 1:
                # commit
                self.initial_states[i] = float(Stat.Commit.value)
        ret_states = []
        for i in range(self.players):
            ret_states.append(copy.copy(self.initial_states))
        if random.random() < 0.5:
            node_crash = random.randint(0, self.players - 1)
            self.node_crash = node_crash
            for i in range(self.players):
                if i != node_crash:
                    a = random.random()
                    if a < 0.5:
                        ret_states[i][node_crash] = float(Stat.Lost.value) # Message Loss

        # count number of abort
        for i in range(self.players):
            cnt = ret_states[i].count(Stat.Abort.value)
            ret_states[i].append(float(cnt))
            cnt = ret_states[i].count(Stat.Lost.value)
            ret_states[i].append(float(cnt))

        return ret_states, node_crash

    def set_states(self, initial_states, node_crash):
        self.initial_states = initial_states
        self.node_crash = node_crash


    """
        Args:
            action: array of action of each node. e.g., [0,1,1] means [abort, commit, commit]
                    'x': for crashed nodes
            states: states of each node. e.g., [[1,2,1,x,y,z], [1,2,1,x,y,z], [1,2,1,x,y,z]]. 
                    x is the count of abort node.
                    y is the number of lost messages
                    z is the action this node select to do.(Will be added after this function call)
    """
    def step(self, actions, states):
        done = False

        if self.current_round == 1:
            self.prev_states = states
            rewards = validate(self, actions, states)
            tmp_states = copy.deepcopy(states)

            if self.node_crash != -1: tmp_states[self.node_crash] = [float(Stat.Lost.value)] * (self.players + 2)
            for i in range(self.players):
                tmp_states[i].append(actions[i]) # Append action at the end of each player's state
            next_state = []
            for i in tmp_states: next_state += i
            next_states = []
            for i in range(self.players):
                next_states.append(next_state)
            self.prev_action = actions

        elif self.current_round == 2:
            for i in range(self.players):
                if i == self.node_crash: continue
                if actions[i] == Act.DoNothing.value: self.final_decision[i] = self.prev_action[i]
                else: self.final_decision[i] = actions[i]
            rewards = validate(self, actions, states)
            next_states = [[0.], [0.], [0.]] # Should not be used in the future
            done = True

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

            td_est = self.td_estimate(state, action, round)

            td_tgt = self.td_target(reward, next_state, done, round)[0]

            loss += self.update_Q_online(td_est, td_tgt)

        return loss / l

    # pick an action using epsilon-greedy approcah
    def act(self, state, epsilon, round):
        if np.random.rand() < epsilon:
            action_idx = np.random.randint(self.action_space.n)
        else:
            state = torch.tensor(state, device=self.device)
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


