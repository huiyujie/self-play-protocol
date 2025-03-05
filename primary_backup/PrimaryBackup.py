import random
import numpy as np

from config import CRASH_RATIO, RECEIVE_CRASH_RATIO
from primary_backup.State import State
from utils import construct_bits_string, log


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
            initial_states[i] = int(State.LocalZero.value)
        if int(states[i]) == 1:
            initial_states[i] = int(State.LocalOne.value)

    for i, env in enumerate(envs):
        env.initial_states = initial_states[:]
        env.state_machine.set_initial(initial_states[i])

    return insert_failure(envs, initial_states, 1, input, nocrash=False)


def step_envs(envs, actions, players, input=None):
    this_func = "PB: step_envs"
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
        return insert_failure(envs, actions[:], current_round + 1, input, nocrash=False)


def insert_failure(envs, input_states, round, input=None, nocrash=False):
    this_func = f"PB: insert_failure, round{round}"
    sample_env = envs[0]
    crash_nodes = sample_env.crash_nodes
    players = sample_env.players
    alive_nodes = set(range(players)) - crash_nodes

    # Specify number of crashed nodes in this round
    if random.random() < CRASH_RATIO or len(alive_nodes) == 1:
        number_of_crashed_node = 0
    else:
        number_of_crashed_node = random.randint(1, len(alive_nodes) - 1)

    if nocrash:
        number_of_crashed_node = 0

    # Randomly select crashed nodes given the number of crashed nodes
    new_crashed_nodes = np.random.choice(
        list(alive_nodes), size=number_of_crashed_node, replace=False
    )
    if input is not None:
        crash, alive, r_comb = input.get_crash_info(round)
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
                log(
                    this_func,
                    2,
                    f"alive{alive_node} <- crash{crash_node}: {r_comb[alive_id][crash_id]}",
                )
                if r_comb[alive_id][crash_id] == 0:
                    envs[alive_node].states[crash_node] = State.Lost.value

    final_messages = [None] * players
    for i, env in enumerate(envs):
        final_messages[i] = env.states[:]

    # Insert history states of each node and update node state
    for i, env in enumerate(envs):
        env.states = [i] + insert_history(env, env.states)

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
