import copy
import time
import random
from collections import deque

import numpy as np
import gym
import torch
import torch.nn.functional as F
from gym import Env, spaces
from enum import Enum

from SelfNet import SelfNetLinear, SelfNetConv2D
from prioritized_memory import Memory
from reward import validate, map_action_to_idx, Act, Stat
from test_input import TestInput
from utils import construct_bits_string, construct_string_tenary

class SelfEnv_NN(Env):
    def __init__(self, players=3, model="FC"):
        super(SelfEnv_NN, self).__init__()
        self.observation_space = spaces.Box(shape=(1,3), low=-1, high=1)

        # Each node can have 3 different actions
        self.action_space = spaces.Discrete(3)

        self.initial_states = [0] * players
        self.current_round = 1
        self.prev_action = [0] * players
        self.final_decision = [None] * players
        self.prev_states = None
        self.node_crash = -1
        self.crash_nodes = set()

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

        self.batch_size = 64
        # self.memory = deque(maxlen=10000)
        self.memory = Memory(10000)
        self.sync_every_iter = 100

    def reset(self):
        self.crash_nodes = set()
        self.current_round = 1
        self.prev_action = [0] * self.players
        self.final_decision = [None] * self.players
        self.prev_states = None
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
            number_crash = 0
        else:
            number_crash = random.randint(1, self.players - 1) # [start, stop] for randint, at least one node alive
        # number_crash = 0
        crashed_nodes = np.random.choice(range(self.players), size=number_crash, replace=False)
        for i in range(self.players):
            if i in crashed_nodes:
                continue
            else:
                for j in crashed_nodes:
                    if random.random() < 0.5:
                        ret_states[i][j] = float(Stat.Lost.value) # Message Loss
        self.crash_nodes = set(crashed_nodes)

        return ret_states

    def set_states(self, initial_states, node_crash):
        self.initial_states = initial_states
        self.crash_nodes = set(node_crash)


    """
        Args:
            action: array of action of each node. e.g., [0,1,1] means [abort, commit, commit]
                    'x': for crashed nodes
            states: states of each node. e.g., [[1,-1,1,x,y,z], [1,-1,1,x,y,z], [1,-1,1,x,y,z]]. 
            [[1,-1,1,z,1,-1,1, z,1,-1,1, z], [1,-1,1,z,1,-1,1, z,1,-1,1, z],[1,-1,1,z,1,-1,1, z,1,-1,1, z]]
                    # x is the count of abort node.
                    # y is the number of lost messages
                    z is the action this node select to do.(Will be added after this function call)
    """
    def step(self, actions, states, infer=False):
        done = False

        if self.current_round == 1:
            self.prev_states = states
            rewards = validate(self, actions, infer)
            tmp_states = copy.deepcopy(states)

            for i in self.crash_nodes: tmp_states[i] = [float(Stat.Lost.value)] * (self.players)
            for i in range(self.players):
                tmp_states[i].append(actions[i]) # Append action at the end of each player's state
            # insert failure to 2nd round
            alivde_nodes = set(range(self.players)) - self.crash_nodes
            if random.random() < 0.5:
                number_of_crashed_node = 0
            else:
                if len(alivde_nodes) == 1:
                    number_of_crashed_node = 0
                else:
                    number_of_crashed_node = random.randint(1, len(alivde_nodes)-1) # [start, stop] for randint
            crashed_nodes = np.random.choice(list(alivde_nodes), size=number_of_crashed_node, replace=False)
            next_states = [None] * self.players
            for i in range(self.players):
                # new crashed node at 2nd round
                if i in crashed_nodes:
                    next_states[i] = sum(tmp_states, [])
                # crashed node at 1st round
                elif i in self.crash_nodes:
                    next_states[i] = sum(tmp_states, [])
                # alive nodes
                else:
                    next_states[i] = sum(tmp_states, [])
                    crash_information = copy.deepcopy(tmp_states)
                    for j in crashed_nodes:
                        crash_information[j] = [float(Stat.Lost.value)] * len(crash_information[j])
                    if random.random() < 0.5:
                        next_states[i] = sum(crash_information, [])
            self.crash_nodes.update(set(crashed_nodes))
            self.prev_action = actions

        elif self.current_round == 2:
            for i in range(self.players):
                if i in self.crash_nodes: continue
                if actions[i] == Act.DoNothing.value: self.final_decision[i] = self.prev_action[i]
                else: self.final_decision[i] = actions[i]
            rewards = validate(self, actions, infer)
            next_states = [[0.] * (self.players+1) * self.players] * self.players # Should not be used in the future
            done = True

        return next_states, rewards, done, []


    def td_estimate(self, state, action, round):
        q_values = self.net(state, "online", round)
        current_Q = q_values[torch.arange(q_values.size(0)).unsqueeze(1), action]
        return current_Q

    @torch.no_grad()
    def td_target(self, reward, next_state, done, round, gamma=0.9):
        next_state_Q = self.net(next_state, "online", round+1)
        best_action_idx = torch.argmax(next_state_Q, axis=1).unsqueeze(1)
        next_Q_values = self.net(next_state, "target", round+1)
        next_Q = next_Q_values[torch.arange(next_Q_values.size(0)).unsqueeze(1), best_action_idx]
        return reward + (1 - done) * gamma * next_Q

    def update_Q_online(self, td_estimate, td_target, is_weights):
        # loss = self.loss_fn(td_estimate, td_target)
        loss = (torch.tensor(is_weights, device=self.device, dtype=torch.float) * F.mse_loss(td_estimate, td_target)).mean()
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
        state = state.unsqueeze(0)
        next_state = next_state.unsqueeze(0)
        td_est = self.td_estimate(state, action, round)
        td_target = self.td_target(reward, next_state, done, round)
        error = abs(td_target - td_est)
        self.memory.add(error.cpu().detach().numpy(), (state, next_state, action, reward, done, round,))
        # self.memory.append((state, next_state, action, reward, done, round,))

    def recall(self):
        batch, idx, is_weights = self.memory.sample(self.batch_size)
        state, next_state, action, reward, done, round = map(torch.stack, zip(*batch))
        return state.squeeze(0), next_state.squeeze(0), action.squeeze(0), reward.squeeze(0), done.squeeze(0), round.squeeze(0), idx, is_weights

    def learn(self, iters):
        if iters % self.sync_every_iter == 0:
            self.sync_Q_target()

        state, next_state, action, reward, done, round, idx, is_weights = self.recall()
        state = state.squeeze(1)
        next_state = next_state.squeeze(1)
        td_est = self.td_estimate(state, action, round)

        td_tgt = self.td_target(reward, next_state, done, round)

        errors = torch.abs(td_tgt - td_est).data.cpu().numpy()
        for i in range(len(idx)):
            self.memory.update(idx[i], errors[i])

        loss = self.update_Q_online(td_est, td_tgt, is_weights)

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
        # No need to pad
        if len(state) != self.players:
            return state

        fill_value = 0.
        output = []
        for i in range(self.players):
            if i == index:
                output += state
                output += [float(Stat.Dummy.value)]
            else:
                output += [fill_value] * (self.players + 1)
        return output

    def check_all_commits(self):
        state = [1.0, 1.0, 1.0]
        for i in range(self.players):
            s = self.pad_input_state(state, i)
            # s = state
            print(s)
            input = torch.tensor(s, device=self.device)
            action_values = self.net(input, model="online", round=1)
            print(action_values)

        state = [1.0, 1.0, 1.0, 2.0, 1.0, 1.0, 1.0, 2.0, 1.0, 1.0, 1.0, 2.0]
        for i in range(self.players):
            s = self.pad_input_state(state, i)
            # s = state
            print(s)
            input = torch.tensor(s, device=self.device)
            action_values = self.net(input, model="online", round=2)
            print(action_values)

