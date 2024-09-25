import random
import time

import numpy as np

from config import (
    ALL_COMMITS_RATIO,
    CRASH_RATIO,
    RECEIVE_CRASH_RATIO,
    IS_ENCODED_HISTORY,
)
from atomic_commit.State import State
from utils import construct_bits_string, log


def reset_envs(envs, players, input=None):
    for env in envs:
        env.my_reset()

    if input is None:
        s = random.randint(0, 2**players - 1)
        if random.random() < ALL_COMMITS_RATIO:
            s = 2**players - 1
    else:
        s = input.get_init()

    # s = 2 ** players - 1
    states = list(construct_bits_string(s, players))
    initial_states = [0] * players
    for i in range(players):
        if int(states[i]) == 0:
            # abort
            initial_states[i] = float(State.LocalAbort.value)
        if int(states[i]) == 1:
            # commit
            initial_states[i] = float(State.LocalCommit.value)

    for i, env in enumerate(envs):
        env.initial_states = initial_states[:]
        env.state_machine.set_initial(initial_states[i])

    insert_failure(envs, initial_states, 1, input, nocrash=False)


def step_envs(envs, actions, players, input=None):
    this_func = "step_envs"
    input_states = [None] * players
    sample_env = envs[0]
    current_round = sample_env.current_round
    crash_nodes = sample_env.crash_nodes
    for i in range(players):
        input_states[i] = actions[i]
        # update state machine
        envs[i].transit(actions[i])

    if current_round == 1:
        insert_failure(envs, input_states, 2, input, nocrash=False)

    elif current_round == 2:
        for env in envs:
            env.states = input_states[:]
            env._done = True


def insert_failure(envs, input_states, round, input=None, nocrash=False):
    this_func = "insert failure"
    sample_env = envs[0]
    crash_nodes = sample_env.crash_nodes
    players = sample_env.players
    alive_nodes = set(range(players)) - crash_nodes
    if random.random() < CRASH_RATIO:
        number_of_crashed_node = 0
    else:
        if len(alive_nodes) == 1:
            number_of_crashed_node = 0
        else:
            # number_of_crashed_node = 1
            number_of_crashed_node = random.randint(
                1, len(alive_nodes) - 1
            )  # [start, stop] for randint
    if nocrash:
        number_of_crashed_node = 0
    # construct pick probability for each node, and the node has made action will have higher probability to be picked
    prob = [0] * len(alive_nodes)
    idx = 0
    for n in alive_nodes:
        if envs[n].has_decision():
            prob[idx] = 0.5
        else:
            prob[idx] = 0.5
        idx += 1
    prob_sum = sum(prob)
    for i in range(len(prob)):
        prob[i] /= prob_sum

    new_crashed_nodes = np.random.choice(
        list(alive_nodes), size=number_of_crashed_node, p=prob, replace=False
    )
    if input is not None:
        crash = input.get_input(round)[0]
        alive = input.get_input(round)[1]
        r_comb = input.get_input(round)[2]
        new_crashed_nodes = crash

    log(this_func, f"new crashed nodes: {new_crashed_nodes}")
    for i in new_crashed_nodes:
        envs[i].crash()
    for idx, env in enumerate(envs):
        next_states = input_states[:]
        if idx in new_crashed_nodes or idx in crash_nodes:
            env.states = next_states[:]
            continue
        # Modify the states due to crash (some message may not be received)
        if input is None:
            for j in range(players):
                if j in crash_nodes:
                    next_states[j] = State.Lost_R2.value
                elif j in new_crashed_nodes:
                    if random.random() < RECEIVE_CRASH_RATIO:
                        if round == 1:
                            next_states[j] = State.Lost_R1.value
                        else:
                            next_states[j] = State.Lost_R2.value
            if IS_ENCODED_HISTORY:
                next_states.insert(0, env.state_machine[-1])
        env.states = next_states[:]

    if input is not None:
        assert len(r_comb) == len(alive)
        for alive_id, alive_node in enumerate(alive):
            for crash_id, crash_node in enumerate(crash):
                log(
                    this_func,
                    f"alive{alive_node} <- crash{crash_node}: {r_comb[alive_id][crash_id]}",
                )
                if r_comb[alive_id][crash_id] == 0:
                    if round == 1:
                        envs[alive_node].states[crash_node] = State.Lost_R1.value
                    else:
                        envs[alive_node].states[crash_node] = State.Lost_R2.value

    crash_nodes.update(set(new_crashed_nodes))
    for env in envs:
        env.crash_nodes = crash_nodes
