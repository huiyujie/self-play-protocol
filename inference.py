import copy

import numpy as np

from test_input import create_test_inputs_3players, create_test_inputs_5players, TestInput
from utils import construct_bits_string


def inference_one(env, Q, setting, verbose):

    states, _ = env.reset()
    done = False
    if setting != None:
        states = env.set_all(setting)

    while not done:
        action = [np.argmax(Q[states[i]]) for i in range(env.players)]
        if env.node_crash != -1: action[env.node_crash] = 'x'
        # print(f"action to do: {action}")
        if env.node_crash != -1: action[env.node_crash] = 'x'
        next_state, reward, done, _ = env.step(action, states)
        if any(i < 0 for i in reward):
            print(f"Initial states: {env.initial_states}")
            print(f"1st Round states: {env.prev_states}")
            print(f"2nd Round states: {states}")
            print(f"1st Round actions: {env.prev_action}")
            print(f"2nd Round actions: {action}")
            print(f"Reward {reward}")
        if verbose and done:
            print(f"Initial states: {env.initial_states}")
            print(f"1st Round states: {env.prev_states}")
            print(f"2nd Round states: {states}")
            print(f"1st Round actions: {env.prev_action}")
            print(f"2nd Round actions: {action}")
            print(f"Reward {reward}")

        states = next_state

def inference_random(env, Q, iter=10, verbose=True):
    for i in range(iter):
        inference_one(env, Q, None, verbose)

def inference_specific(env, Q, verbose=True):
    all_settings = []
    if env.players == 3:
        all_settings = create_test_inputs_3players()
    if env.players == 5:
        all_settings = create_test_inputs_5players()

    for s in all_settings:
        inference_one(env, Q, s, verbose)

def inference_all(env, Q, players=3, verbose=False):
    all_settings = []
    for i in range(players):
        states = list(construct_bits_string(i, players))

        initial_states = []
        for i in range(players):
            initial_states.append(copy.copy(states))

        # j defines crashed node
        for j in range(players):
            node_crash = j
            rest_nodes = list(range(players))
            rest_nodes.remove(node_crash)
            # k defines message loss scenarios
            for k in range(4):
                tmp_initial_states = copy.deepcopy(initial_states)
                tmp_initial_states[node_crash].append("(x)")
                if k == 0: pass
                if k == 1 or k == 2: tmp_initial_states[rest_nodes[k-1]][node_crash] = 'x'
                if k == 3:
                    tmp_initial_states[rest_nodes[0]][node_crash] = 'x'
                    tmp_initial_states[rest_nodes[1]][node_crash] = 'x'

                t = TestInput([''.join(i) for i in tmp_initial_states], [int(n) for n in states], node_crash)
                all_settings.append(t)

        t = TestInput([''.join(i) for i in initial_states], [int(n) for n in states], -1)
        all_settings.append(t)

    for s in all_settings:
        inference_one(env, Q, s, verbose)