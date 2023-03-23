import random
import time
import copy

from reward import Stat, Act
from utils import construct_bits_string, log

import numpy as np



'''
    The initial states should be set and failure should be inserted after this function call
'''
def reset_envs(envs, players):
    this_func = "RESET_ENVS"
    for env in envs:
        env.my_reset()

    random.seed(time.perf_counter())
    s = random.randint(0, 2 ** players - 1)
    states = list(construct_bits_string(s, players))
    initial_states = [0] * players
    for i in range(players):
        if int(states[i]) == 0:
            # abort
            initial_states[i] = float(Stat.Abort.value)
        if int(states[i]) == 1:
            # commit
            initial_states[i] = float(Stat.Commit.value)

    for env in envs:
        env.initial_states = initial_states[:]

    # insert failure
    if random.random() < 0.5:
        number_crash = 0
    else:
        number_crash = random.randint(1, players - 1)  # [start, stop] for randint, at least one node alive
    crashed_nodes = np.random.choice(range(players), size=number_crash, replace=False)
    ret_states = []
    for i in range(players):
        ret_states.append(initial_states[:])
    for i in range(players):
        if i in crashed_nodes:
            continue
        else:
            for j in crashed_nodes:
                if random.random() < 0.5:
                    ret_states[i][j] = float(Stat.Lost.value)  # Message Loss

    for i, env in enumerate(envs):
        env.states = ret_states[i][:]
        env.crash_nodes = set(crashed_nodes)
    log(this_func, f"crash_nodes: {envs[0].crash_nodes}")
'''
2nd round message exchange and set states
'''
def step_envs(envs, action, players):
    this_func = "STEP_ENVS"
    sample_env = envs[0]
    current_round = sample_env.current_round
    crash_nodes = sample_env.crash_nodes

    if current_round == 1:
        tmp_states = [None] * players

        for i in range(players):
            tmp_states[i] = envs[i].states[:]
            if i in crash_nodes:
                tmp_states[i] = [float(Stat.Lost.value)] * (players + 1)
            else:
                tmp_states[i].append(action[i])  # Append action at the end of each player's state
        # insert failure to 2nd round
        alivde_nodes = set(range(players)) - crash_nodes
        if random.random() < 0.5:
            number_of_crashed_node = 0
        else:
            if len(alivde_nodes) == 1:
                number_of_crashed_node = 0
            else:
                number_of_crashed_node = random.randint(1, len(alivde_nodes) - 1)  # [start, stop] for randint
        crashed_nodes = np.random.choice(list(alivde_nodes), size=number_of_crashed_node, replace=False)
        next_states = [None] * players
        for i in range(players):
            # new crashed node at 2nd round
            if i in crashed_nodes:
                next_states[i] = sum(tmp_states, [])
            # crashed node at 1st round
            elif i in crash_nodes:
                next_states[i] = sum(tmp_states, [])
            # alive nodes
            else:
                next_states[i] = sum(tmp_states, [])
                crash_information = copy.deepcopy(tmp_states)
                for j in crashed_nodes:
                    crash_information[j] = [float(Stat.Lost.value)] * len(crash_information[j])
                if random.random() < 0.5:
                    next_states[i] = sum(crash_information, [])
        crash_nodes.update(set(crashed_nodes))

        for i, env in enumerate(envs):
            env.states = next_states[i]
            env.crash_nodes = crash_nodes
            env.prev_action = action
        log(this_func, f"crash nodes: {envs[0].crash_nodes}")
    elif current_round == 2:
        final_decision = [None] * players
        prev_action = sample_env.prev_action
        for i in range(players):
            if i in crash_nodes: continue
            # To avoid conflict decisions between two servers, we need to check their final decisions
            # Set the final decision as the first decision it made.
            if prev_action[i] == Act.DoNothing.value:
                final_decision[i] = action[i]
            else:
                final_decision[i] = prev_action[i]
        next_states = [[0] * (players + 1) * players] * players  # Should not be used in the future
        for i, env in enumerate(envs):
            env.final_decision = final_decision
            env.states = next_states[i]
            env._done = True
