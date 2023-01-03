import concurrent.futures
import copy

import numpy as np

from State import State
from test_input import create_test_inputs_3players, create_test_inputs_5players, TestInput
from utils import construct_bits_string, get_all_combinations


def inference_one(players, Q, setting, verbose=False):
    # This env only lives for this one evaluation
    env = State(players)
    done = False
    if setting != None:
        states = env.set_all(setting)

    while not done:
        action = [np.argmax(Q[states[i]]) for i in range(env.players)]
        if env.node_crash != -1: action[env.node_crash] = 'x'
        # print(f"action to do: {action}")
        next_state, reward, done, _ = env.step(action, states)
        if any(i < 0 for i in reward):
            if verbose:
                print(f"Initial states: {env.initial_states}")
                print(f"1st Round states: {env.prev_states}")
                print(f"2nd Round states: {states}")
                print(f"1st Round actions: {env.prev_action}")
                print(f"2nd Round actions: {action}")
                print(f"Reward {reward}")
                print(Q[states[0]])
            return False
        if verbose and done:
            print(f"Initial states: {env.initial_states}")
            print(f"1st Round states: {env.prev_states}")
            print(f"2nd Round states: {states}")
            print(f"1st Round actions: {env.prev_action}")
            print(f"2nd Round actions: {action}")
            print(f"Reward {reward}")

        states = next_state

    # Check wether it can commit when all initial states are commit and no node crashing
    # In this case, the rewards should be 50.
    # If all rewards are 0, meanings they cannot commit.
    if env.initial_states == [1] * env.players and env.node_crash == -1:
        # print(env.final_decision)
        # print(reward)
        if sum(reward) == 0:
            return False
        # print(env.final_decision)
    return True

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

def inference_all(players, Q, settings, verbose=False):
    failed = 0 # count number of failure
    for s in settings:
        ret = inference_one(players, Q, s, verbose)
        if not ret:
            failed += 1

    return failed

def batch(items, batch_size):
    l = len(items)
    for ndx in range(0, l, batch_size):
        yield items[ndx:min(ndx + batch_size, l)]

#TODO: finish parallel inference
def inference_all_parallel(players, Q, settings, verbose=False):
    executor = concurrent.futures.ProcessPoolExecutor(16)
    futures = [executor.submit(inference_all, players, Q, s) for s in batch(settings, len(settings)//16)]
    concurrent.futures.wait(futures)
    results = [f.result() for f in futures]
    failed = sum(results)
    return failed

def get_all_settings(players):
    all_settings = []
    for i in range(2**players):
        states = list(construct_bits_string(i, players))

        initial_states = []
        for i in range(players):
            initial_states.append(copy.copy(states))

        # j defines crashed node
        for j in range(players):
            # rest_nodes: all nodes index except the crashed node
            node_crash = j
            rest_nodes = list(range(players))
            rest_nodes.remove(node_crash)
            # get all possible combinations that alive nodes may or may not get message from crashed node
            combs = get_all_combinations(rest_nodes)

            # k defines message loss scenarios
            for k in combs:
                tmp_initial_states = copy.deepcopy(initial_states)
                tmp_initial_states[node_crash].append("(x)")
                if len(k) != 0:
                    for c in k:
                        tmp_initial_states[c][node_crash] = 'x'

                t = TestInput([''.join(i) for i in tmp_initial_states], [int(n) for n in states], node_crash)
                all_settings.append(t)

        t = TestInput([''.join(i) for i in initial_states], [int(n) for n in states], -1)
        all_settings.append(t)

    return all_settings