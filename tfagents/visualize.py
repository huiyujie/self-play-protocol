from tf_agents.environments import tf_py_environment

from checkpoint import restore_policy
from MultiSM import MultiStateMachine
from AtomicCommitSMEnv import AtomicCommitSMEnv
from utils import parse_arg
import itertools
import numpy as np

from tf_agents.trajectories import time_step as ts

all_state = [0, 1, 2, 3, 4]
all_initial = [4, 5, 6]

def transition(start_state, position, players, policy, env, tf_env):
    edges = {}
    combinations = list(itertools.product(all_state, repeat=players - 1))
    for comb in combinations:
        comb = list(comb)
        comb.insert(position, start_state)
        env.states = comb
        time_step = tf_env.reset()
        action_step = policy.action(time_step)
        action = int(action_step.action)
        if action in edges:
            edges[action].append(time_step.observation.numpy()[0].tolist())
        else:
            edges[action] = [time_step.observation.numpy()[0].tolist()]

    for key in edges:
        print(f"{start_state} --> {key}")
        for l in edges[key]:
            print(f"{l} ---> {key}")

def initial_transit(start_state, position, players, policy, env, tf_env):
    edges = {}
    combinations = list(itertools.product(all_initial, repeat=players - 1))
    for comb in combinations:
        comb = list(comb)
        comb.insert(position, start_state)
        env.states = comb
        time_step = tf_env.reset()
        action_step = policy.action(time_step)
        action = int(action_step.action)
        if action in edges:
            edges[action].append(time_step.observation.numpy()[0].tolist())
        else:
            edges[action] = [time_step.observation.numpy()[0].tolist()]

    for key in edges:
        print(f"{start_state} --> {key}")
        for l in edges[key]:
            print(f"{l} ---> {key}")

def visualize():
    pass


if __name__ == "__main__":
    opt = parse_arg()
    if opt.load_dir:
        print(f"LOAD policy from {opt.load_dir}")
        policy = restore_policy(opt.load_dir)
    else:
        print("ERROR! no load dir provided")
        exit()

    multi_sm = MultiStateMachine(opt.players)
    env = AtomicCommitSMEnv(opt.players, 0, multi_sm)
    tf_env = tf_py_environment.TFPyEnvironment(env)
    player_idx = 0
    initial_transit(6, player_idx, opt.players, policy, env, tf_env)
    transition(0, player_idx, opt.players, policy, env, tf_env)