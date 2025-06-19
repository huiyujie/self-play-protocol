import random
import time

import numpy as np

from config import ALL_COMMITS_RATIO, CRASH_RATIO, RECEIVE_CRASH_RATIO, IS_ENCODED_HISTORY
from atomic_commit.State import State
from utils import construct_bits_string, evenly_distributed_crash_with_survival, log


def reset_envs(envs, players, input=None):
    for env in envs:
        env.my_reset()

    if input is None:
        s = random.randint(0, 2**players - 1)
    else:
        s = input.get_init()

    states = list(construct_bits_string(s, players))
    initial_states = [0] * players
    for i in range(players):
        if int(states[i]) == 0:
            # abort
            initial_states[i] = int(State.LocalAbort.value)
        if int(states[i]) == 1:
            # commit
            initial_states[i] = int(State.LocalCommit.value)

    for i, env in enumerate(envs):
        env.initial_states = initial_states[:]
        env.state_machine.set_initial(initial_states[i])

    return insert_failure(envs, initial_states, 1, envs[0].encode_history, envs[0].encode_id, input.get_crash_info(0))


def step_envs(envs, actions, players, input=None):
    this_func = "AC: step_envs"
    current_round = envs[0].current_round
    num_round = envs[0].num_round

    # replace actions to lost if the node is crashed
    for i in range(players):
        if i in envs[0].crash_nodes:
            actions[i] = State.Lost.value

    for i in range(players):
        envs[i].transit(actions[i])

    if current_round == num_round:
        for env in envs:
            # env.states = actions[:]
            env._done = True
    else:
        return insert_failure(envs, actions[:], current_round + 1, envs[0].encode_history, envs[0].encode_id, input)


def insert_failure(envs, input_states, round, history, encode_id, input=None):
    this_func = f"AC: insert_failure, round{round}"
    sample_env = envs[0]
    crash_nodes = sample_env.crash_nodes
    players = sample_env.players
    alive_nodes = set(range(players)) - crash_nodes

    # Randomly select crashed nodes
    new_crashed_nodes = evenly_distributed_crash_with_survival(alive_nodes)
    if input is not None:
        crash, alive, r_comb = input.get_info()
        new_crashed_nodes = crash
    log(this_func, 2, f"new crashed nodes: {new_crashed_nodes}")
    for i in new_crashed_nodes:
        envs[i].crash()

    # Update states for each node
    receive = []
    for i, env in enumerate(envs):
        receive_i = []
        next_states = input_states[:]
        if i in new_crashed_nodes or i in crash_nodes:
            env.states = next_states[:]
            continue
        # Modify the states due to crash (some message may not be received)
        if input is None:
            for j in range(players):
                if j in crash_nodes:
                    next_states[j] = State.Lost.value
                elif j in new_crashed_nodes:
                    if random.random() < RECEIVE_CRASH_RATIO:
                        next_states[j] = State.Lost.value
                        receive_i.append(0)
                    else:
                        receive_i.append(1)
            receive.append(receive_i[:])
        env.states = next_states[:]

    # Update receive status if it's set
    if input is not None:
        assert len(r_comb) == len(alive)
        for alive_id, alive_node in enumerate(alive):
            for crash_id, crash_node in enumerate(crash):
                log(this_func, 2, f"alive{alive_node} <- crash{crash_node}: {r_comb[alive_id][crash_id]}")
                if r_comb[alive_id][crash_id] == 0:
                    envs[alive_node].states[crash_node] = State.Lost.value

    final_messages = [None] * players
    for i, env in enumerate(envs):
        final_messages[i] = env.states[:]

    # Insert history states of each node and update node state
    for i, env in enumerate(envs):
        if history:
            if encode_id:
                env.states = [i] + [round - 1] + insert_history(env, env.states)
            else:
                env.states = [round - 1] + insert_history(env, env.states)
        else:
            if encode_id:
                env.states = [i] + [round - 1] + env.states
            else:
                env.states = [round - 1] + env.states

    # Update crash_nodes
    crash_nodes.update(set(new_crashed_nodes))
    for env in envs:
        env.crash_nodes = crash_nodes

    # Have to update env.prev_messages after insert_history, because insert_history will use env.prev_messages
    for i, env in enumerate(envs):
        env.prev_messages = final_messages[i][:]
    # Return receive status for each alive node to MCTS, so that it can differentiate the CrashNode
    if input is None:
        return receive
    return [list(item) for item in r_comb]


def insert_history(env, input_state):
    output_state = []
    for i in range(len(input_state)):
        output_state.append(input_state[i])
        if env.prev_messages is None:
            output_state.append(State.Dummy.value)
        else:
            output_state.append(env.prev_messages[i])

    return output_state
