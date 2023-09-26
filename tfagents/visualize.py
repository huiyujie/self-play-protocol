from tf_agents.environments import tf_py_environment

from checkpoint import restore_policy
from MultiSM import MultiStateMachine
from AtomicCommitSMEnv import AtomicCommitSMEnv
from SM import State, meanings
from config import configuration
from utils import parse_arg
import itertools
import numpy as np

from tf_agents.trajectories import time_step as ts

round2 = [State.Commit.value, State.Abort.value, State.DoNothingCommit.value, State.Lost_R2.value]
round1 = [State.Lost_R1.value, State.LocalCommit.value, State.LocalAbort.value]
never_seen_list = [
    [1,1,3], [1,3,1], [3,1,1],
    [3,1,3], [3,3,1], [1,3,3],
    [2,2,3], [2,3,2], [3,2,2],
    [3,2,3], [3,3,2], [2,3,3],

]
def round2_transition(players, policy, env, tf_env):
    edges = {}
    combinations = list(itertools.product(round2, repeat=players))
    for comb in combinations:
        comb = list(comb)
        env.states = comb
        time_step = tf_env.reset()
        action_step = policy.action(time_step)
        action = int(action_step.action) + 1
        print(f"{','.join(map(str, comb))}:{action}")
        if action in edges:
            edges[action].append(time_step.observation.numpy()[0].tolist())
        else:
            edges[action] = [time_step.observation.numpy()[0].tolist()]

    for key in edges:
        for state in [State.Commit.value, State.Abort.value, State.DoNothingCommit.value]:
            print(f"{meanings[state]} --> {meanings[key]}")
            for edge in edges[key]:
                if edge in never_seen_list:
                    continue
                if State.Commit.value in edge and State.Abort.value in edge:
                    continue
                if state in edge:
                    print(edge)

def round1_transition(players, policy, env, tf_env):
    edges = {}
    combinations = list(itertools.product(round1, repeat=players))
    for comb in combinations:
        comb = list(comb)
        env.states = comb
        time_step = tf_env.reset()
        action_step = policy.action(time_step)
        action = int(action_step.action) + 1
        print(f"{','.join(map(str, comb))}:{action}")
        if action in edges:
            edges[action].append(time_step.observation.numpy()[0].tolist())
        else:
            edges[action] = [time_step.observation.numpy()[0].tolist()]

    for key in edges:
        for state in [State.LocalCommit.value, State.LocalAbort.value]:
            print(f"{meanings[state]} --> {meanings[key]}")
            for edge in edges[key]:
                if state in edge:
                    print(edge)

def all_transisions(players, policy, env, tf_env):
    edges = {}
    combinations = list(itertools.product([1,2,3,4,5,6,7], repeat=players))
    for comb in combinations:
        comb = list(comb)
        if comb == [7, 7, 7]:
            print("7,7,7:1")
            continue
        env.states = comb
        time_step = tf_env.reset()
        action_step = policy.action(time_step)
        action = int(action_step.action) + 1
        print(f"{','.join(map(str, comb))}:{action}")
        if action in edges:
            edges[action].append(time_step.observation.numpy()[0].tolist())
        else:
            edges[action] = [time_step.observation.numpy()[0].tolist()]

def visualize():
    pass


if __name__ == "__main__":
    opt = parse_arg()
    if opt.load_dir:
        # print(f"LOAD policy from {opt.load_dir}")
        policy = restore_policy(opt.load_dir)
    else:
        print("ERROR! no load dir provided")
        exit()

    multi_sm = MultiStateMachine(opt.players)
    env = AtomicCommitSMEnv(opt.players, 0, multi_sm, None)
    tf_env = tf_py_environment.TFPyEnvironment(env)
    player_idx = 0

    round1_transition(opt.players, policy, env, tf_env)
    round2_transition(opt.players, policy, env, tf_env)
    # all_transisions(opt.players, policy, env, tf_env)