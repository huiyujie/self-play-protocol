from tf_agents.environments import tf_py_environment
from tf_agents.trajectories import time_step as ts

from MultiSM import MultiStateMachine
from AtomicCommitSMEnv import AtomicCommitSMEnv
from collections import defaultdict

import numpy as np

from inference import evaluator, get_meanings
from SM import meanings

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
        self.evaluator = evaluator(players)

        self.localcommits_lost_typ1_dict = dict()
        self.localcommits_lost_typ2_dict = dict()
        self.all_localcommits_dict = dict()
        self.donothing_lost_type1_dict = dict()
        self.donothing_lost_type2_dict = dict()
        self.anylocalabort_type1_dict = dict()
        self.all_donothing_dict = dict()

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
        action_step = self.policy.action(time_step)
        print(self.agent._q_network(time_step.observation)[0].numpy())
        print(f"{state} ({get_meanings(state)}) ---> {int(action_step.action)} ({meanings[int(action_step.action)]})")

    def parse_exp(self, exp):
        exp_np = exp.observation.numpy()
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

    def get_action_counts(self):
        self.get_count()
        ret = sorted(self.all_next_states.items(), key=lambda kv: kv[1], reverse=True)
        print(f"next state occurrence: {ret}")
        self.all_next_states.clear()
        print(f"actions made: {self.actions}")
        self.actions = [0] * 4

    def get_count(self):
        print(f"Occurrence: {self.count}")
        self.count = 0

    def get_action_reward_count(self, exp):
        self.update_dicts(exp, self.evaluator.localcommits_lost_typ1,
                          self.localcommits_lost_typ1_dict, 1)
        self.update_dicts(exp, self.evaluator.localcommits_lost_typ2,
                          self.localcommits_lost_typ2_dict, 1)
        self.update_dicts(exp, self.evaluator.all_localcommits_allcomb,
                          self.all_localcommits_dict, 1)
        self.update_dicts(exp, self.evaluator.any_localabort_type1_allcomb,
                          self.anylocalabort_type1_dict, 1)
        self.update_dicts(exp, self.evaluator.donothing_lost_typ1_allcomb,
                          self.donothing_lost_type1_dict, 2)
        self.update_dicts(exp, self.evaluator.donothing_lost_typ2_allcomb,
                          self.donothing_lost_type2_dict, 2)
        self.update_dicts(exp, self.evaluator.all_donothing_allcomb,
                          self.all_donothing_dict, 2)

    def update_dicts(self, exp, arrays, track_dict, round):
        exp_np = exp.observation.numpy()
        condition = [np.all(exp_np == array, axis=2) for array in arrays]
        index = np.where(np.logical_or.reduce(condition))
        index = index[0][np.where(index[1] == 0)]
        if round == 1:
            rewards = exp.reward.numpy()[index, 1] * 0.5
        elif round == 2:
            rewards = exp.reward.numpy()[index, 0] * 0.5
        actions = exp.action.numpy()[index, 0]

        for a, c in zip(actions, rewards):
            if a in track_dict.keys():
                if c in track_dict[a].keys():
                    track_dict[a][c] += 1
                else:
                    track_dict[a][c] = 1
            else:
                track_dict[a] = dict()
                track_dict[a][c] = 1

    def compute_expectation(self, track_dict):
        for action in track_dict.keys():
            sum = 0
            action_cnt = 0
            for reward in track_dict[action].keys():
                sum += reward * track_dict[action][reward]
                action_cnt += track_dict[action][reward]
            print(f"action: {action} ({meanings[action]}) (cnt: {action_cnt}) sum: {sum:.4f}, mean: {sum / action_cnt:.4f}")
    def track_all_states(self):
        print("------------------------------")
        print("|Localcommits and Lost (typ1)|")
        print("------------------------------")
        print(self.localcommits_lost_typ1_dict)
        self.compute_expectation(self.localcommits_lost_typ1_dict)
        self.track_one_state([6, 4, 4])
        print("------------------------------")
        print("|Localcommits and Lost (typ2)|")
        print("------------------------------")
        print(self.localcommits_lost_typ2_dict)
        self.compute_expectation(self.localcommits_lost_typ2_dict)
        self.track_one_state([6, 6, 4])
        print("------------------")
        print("|All Localcommits|")
        print("------------------")
        print(self.all_localcommits_dict)
        self.compute_expectation(self.all_localcommits_dict)
        self.track_one_state([6, 6, 6])
        print("---------------------------------")
        print("|Anylocalabort and Lost (type 1)|")
        print("---------------------------------")
        print(self.anylocalabort_type1_dict)
        self.compute_expectation(self.anylocalabort_type1_dict)
        self.track_one_state([5, 5, 4])
        print("-----------------------------")
        print("|Donothing and Lost (type 1)|")
        print("-----------------------------")
        print(self.donothing_lost_type1_dict)
        self.compute_expectation(self.donothing_lost_type1_dict)
        self.track_one_state([2, 4, 4])
        print("-----------------------------")
        print("|Donothing and Lost (type 2)|")
        print("-----------------------------")
        print(self.donothing_lost_type2_dict)
        self.compute_expectation(self.donothing_lost_type2_dict)
        self.track_one_state([2, 2, 4])
        print("---------------")
        print("|All Donothing|")
        print("---------------")
        print(self.all_donothing_dict)
        self.compute_expectation(self.all_donothing_dict)
        self.track_one_state([2, 2, 2])


    def clear_all(self):
        self.all_localcommits_dict.clear()
        self.localcommits_lost_typ1_dict.clear()
        self.localcommits_lost_typ2_dict.clear()
        self.anylocalabort_type1_dict.clear()
        self.donothing_lost_type1_dict.clear()
        self.donothing_lost_type2_dict.clear()
        self.all_donothing_dict.clear()
