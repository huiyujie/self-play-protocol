import itertools
import random

import numpy as np
from MultiSM import MultiStateMachine
from primary_backup.PrimaryBackup import reset_envs, step_envs
from primary_backup.PrimaryBackupEnv import PrimaryBackupEnv
from primary_backup.State import State
from utils import construct_bits_string, log


class Env:
    def __init__(self, players):
        self.players = players
        self.round = 1
        self.done = False
        self.states = None  # states of all nodes
        self.prev_states = None  # states of all nodes in the previous round
        self.initial_states = None
        self.transitions = []
        self.is_alive = True

    def set_init(self, s):
        states = list(construct_bits_string(s, self.players))
        initial_states = [0] * self.players
        for i in range(self.players):
            if int(states[i]) == 0:
                initial_states[i] = int(State.LocalZero.value)
            if int(states[i]) == 1:
                initial_states[i] = int(State.LocalOne.value)


class EnvManager:
    def __init__(self, players, protocol):
        self.players = players
        self.round = 1
        self.done = False
        self.action_space = 4
        multi_sm = MultiStateMachine(players, protocol)
        self.envs = [
            PrimaryBackupEnv(players, i, 2, multi_sm, is_training=True)
            for i in range(players)
        ]

    def get_actions(self):
        """
        Get all possible actions based on currenct state
        """
        func = "get_actions"
        actions = [
            State.Zero.value,
            State.One.value,
            State.DoNothing_One.value,
            State.DoNothing_Zero.value,
        ]
        alive_idx = self.get_alive_nodes()
        crash_idx = self.get_crash_nodes()
        log(func, f"crash_idx: {crash_idx}")
        combinations = list(itertools.product(actions, repeat=len(alive_idx)))
        all_combs = []
        for comb in combinations:
            comb = list(comb)
            full_comb = [
                State.Lost.value if i in crash_idx else comb.pop(0)
                for i in range(self.players)
            ]
            all_combs.append(full_comb)

        return all_combs

    def step(self, actions):
        step_envs(self.envs, actions, self.players)
        # Need to explicitly increase the round number because this is increased in _step() in PrimaryBackupEnv
        # But we will not call _step in this implementation
        for env in self.envs:
            env.current_round += 1

    def init(self):
        reset_envs(self.envs, self.players)

    def get_rewards(self):
        rewards = [env.reward() for env in self.envs]
        for i in range(self.players):
            if i not in self.envs[0].crash_nodes:
                log("EnvManager: get_rewards", f"get reward: {rewards[i]}")
                return rewards[i]

    def is_done(self):
        return self.envs[0]._done

    def get_alive_nodes(self):
        return [i for i in range(self.players) if i not in self.envs[0].crash_nodes]

    def get_crash_nodes(self):
        return self.envs[0].crash_nodes

    def get_env(self, id):
        assert id < self.players
        return self.envs[id]

    def get_current_states(self):
        current_state = [env.states for env in self.envs]
        all_transitions = [env.state_machine.get_transitions() for env in self.envs]
        log("EnvManager: get_current_states", f"Current state: {current_state}")
        log("EnvManager: get_current_states", f"Transitions: {all_transitions}")
        return current_state, all_transitions
