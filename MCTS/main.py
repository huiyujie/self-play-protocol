import gc
import sys
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
from typing import List

# Add the project root directory to sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
print(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from Timer import Timer
import tensorflow as tf
import random
import numpy as np
import multiprocessing
from multiprocessing import Pool
from import_functions import import_states
from Enviroment import EnvManager
from MCTS import MCTS
from fix_logic import fix, unfix
from util import softmax
from model import AlphaNet
from utils import hash_observation, log, parse_arg
from primary_backup.State import State
from action_freezer import ActionFreezer
from informal_verifier import Verifier, informal_verify
from StateActionTracker import StateActionStack
from generate_combs import Info, generate_all_combs, generate_all_combs_nocrash

# os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
# tf.get_logger().setLevel("ERROR")


def prepare_train_data(
    model, value_buffer, policy_buffer, actions, states, policies, rewards, lost_value, is_greedy=False, debug=False
):
    func = "prepare_train_data"
    assert len(states) == len(policies)
    assert len(states[0]) == len(actions[0])
    for round in range(len(states)):
        for i in range(len(states[round])):
            # If it crashed at this around, we don't need to put it into training buffer.
            # But if it make some decision at previous round, we need to put it into training buffer.
            if actions[round][i] is lost_value:
                continue

            # If rewards is 0, it means it crashed and no decision have been made, no need to put it into training buffer.
            if rewards[i] != 0:
                value_target = rewards[i]
                value_buffer.append((states[round][i], value_target, actions[round][i]))
                if debug:
                    print(
                        f"Store train sample: state: {states[round][i]}, action: {actions[round][i]}, value_target: {value_target}"
                    )
            if not is_greedy:
                policy_buffer.append((states[round][i], policies[round][i]))
                policy_output = softmax(np.squeeze(model.predict_policy(states[round][i])))
                if debug:
                    print(
                        f"Store train sample: state: {states[round][i]}, policy_target: {policies[round][i]}, policy_output: {policy_output}"
                    )


# Return whether new state is fixed
def self_play(opt, model, dfs_tracker, value_buffer, policy_buffer, all_combs, failed_id, is_fix=False):
    func = "self_play"
    players = opt.players
    env_mgr = EnvManager(players, opt.protocol, opt.rounds)
    fixed = False  # Whether an action is fixed for one state
    unfixed = False  # Whether an action is unfixed for one state
    fix_cnt = 0
    StateClass = import_states(opt.protocol)

    for self_play_idx in range(50):
        if random.random() < 0.2:
            setting_id = random.choices(failed_id, k=1)[0]
            print(f"pick setting: {setting_id}")
            setting = all_combs[setting_id]
        else:
            setting_id = random.choices(range(len(all_combs)), k=1)[0]
            print(f"randomly pick setting: {setting_id}")
            setting = all_combs[setting_id]
        env_mgr.init(setting)
        init_key = env_mgr.construct_crash_key()
        mcts = MCTS(model, players, init_key, opt.protocol)
        states = [[] for _ in range(opt.rounds)]
        policies = [[] for _ in range(opt.rounds)]
        actions = [[] for _ in range(opt.rounds)]
        while not env_mgr.is_done():
            current_round = env_mgr.get_zero_based_round()
            action, pi_target = mcts.execute(env_mgr, dfs_tracker, 2000)

            log(func, 1, f"selected move, actions: {action}")
            for i in range(players):
                states[current_round].append(env_mgr.get_states(i))
                policies[current_round].append(pi_target[i])
                actions[current_round].append(action[i])
            env_mgr.step(action, setting)
            if env_mgr.is_done():
                break
            mcts.update_tree(env_mgr, action)
        env_mgr.print_current_states()
        if opt.debug:
            mcts.visualize_tree(mcts.root, 0)
        rewards = env_mgr.get_rewards()

        # Fix action for simulation
        if is_fix and fix_cnt < 1:
            fixed = fix(opt.rounds, dfs_tracker, env_mgr, states, policies, actions)
            if fixed:
                fix_cnt += 1
        if is_fix and any(r < 0 for r in rewards):
            unfixed = unfix(opt.rounds, dfs_tracker, env_mgr, states, rewards, actions)
            if unfixed:
                print("unfixed")

        log(func, 1, f"rewards: {rewards}")
        prepare_train_data(
            model,
            value_buffer,
            policy_buffer,
            actions,
            states,
            policies,
            rewards,
            lost_value=StateClass.Lost.value,
            is_greedy=False,
            debug=True,
        )
        del mcts
    return fixed or unfixed


def self_play_greedy(opt, model, value_buffer, policy_buffer, all_combs, failed_id):
    func = "self_play_greedy"
    players = opt.players
    env_mgr = EnvManager(players, opt.protocol, opt.rounds)
    for self_play_idx in range(50):
        if random.random() < 0.8:
            setting_id = random.choices(failed_id, k=1)[0]
            print(f"pick setting: {setting_id}")
            setting = all_combs[setting_id]
        else:
            setting_id = random.choices(range(len(all_combs)), k=1)[0]
            print(f"randomly pick setting: {setting_id}")
            setting = all_combs[setting_id]
        env_mgr.init(setting)
        states = [[] for _ in range(opt.rounds)]
        actions = [[] for _ in range(opt.rounds)]
        policies = [[] for _ in range(opt.rounds)]
        while not env_mgr.is_done():
            current_round = env_mgr.get_zero_based_round()
            action_set = []
            for i in range(players):
                if i in env_mgr.get_alive_nodes():
                    values = model.predict_all_values(env_mgr.get_states(i), env_mgr.action_space)
                    cutoff_idx = 2  # Used to limit action space (e.g., Only do nothing at 1st round)
                    if current_round == opt.rounds - 1:  # Last round
                        action = np.argmax(np.array(values))
                    else:  # Not last round
                        action = np.argmax(np.array(values[cutoff_idx:])) + cutoff_idx
                    if model.get_simulation_result(env_mgr.get_states(i)) is not None:
                        action = model.get_simulation_result(env_mgr.get_states(i))
                        print(f"{env_mgr.get_states(i)} is fixed to {action}")
                    action_set.append(action)
                else:
                    action = State.Lost.value
                    action_set.append(State.Lost.value)

                states[current_round].append(env_mgr.get_states(i))
                actions[current_round].append(action)
                policies[current_round].append(np.zeros(env_mgr.action_space))

            env_mgr.step(action_set, setting)
            if env_mgr.is_done():
                break

        rewards = env_mgr.get_rewards()
        prepare_train_data(
            model, value_buffer, policy_buffer, actions, states, policies, rewards, is_greedy=True, debug=opt.debug
        )


def evaluate(opt, verifier, model_path):
    all_combs_id = range(len(verifier.all_combs))
    pass_all, failed_cases = informal_verify(
        opt, model_path, verifier, verifier.all_combs, all_combs_id, verifier.num_process, is_testall=True, is_log=False
    )
    return pass_all, failed_cases


def main():
    opt = parse_arg()
    print(opt)

    # Init model
    if opt.protocol == "primary_backup":
        curr_model = AlphaNet(opt.players * 2 + 1, 4)
    elif opt.protocol == "distributed_locking":
        curr_model = AlphaNet(opt.players + 1, 2)
    elif opt.protocol == "atomic_commit":
        curr_model = AlphaNet(opt.players + 1, 3)

    # Generate all inputs
    if opt.protocol == "primary_backup" or opt.protocol == "atomic_commit":
        all_combs: List[Info] = generate_all_combs(opt.players, opt.rounds)
    else:
        all_combs: List[Info] = generate_all_combs_nocrash(opt.players, opt.rounds)

    # Init verifier
    freezer = ActionFreezer(opt.protocol, enable_freeze=opt.freeze)
    v = Verifier(8, all_combs, freezer)

    # Init StateActionStack
    dfs_tracker = StateActionStack()

    value_buffer = []
    policy_buffer = []
    buffer_size = 10000
    best_failed = len(all_combs)
    need_to_unfix_cnt = 0

    # Load existing model
    if opt.load_dir:
        curr_model.load(opt.load_dir)
        _, failed_cases = evaluate(opt, v, opt.load_dir)
        best_failed = len(failed_cases)
    else:
        failed_cases = range(len(all_combs))

    for iter_idx in range(1200):
        is_fix = opt.fix and (iter_idx % 20 == 0)
        ret = self_play(
            opt, curr_model, dfs_tracker, value_buffer, policy_buffer, all_combs, failed_cases, is_fix=is_fix
        )
        print(f"Current value buffer size: {len(value_buffer)}, policy buffer size: {len(policy_buffer)}")
        curr_model.train(value_buffer, policy_buffer, 10)
        if len(value_buffer) > buffer_size:
            value_buffer = value_buffer[-int(buffer_size / 2) :]
        if len(policy_buffer) > buffer_size:
            policy_buffer = policy_buffer[-int(buffer_size / 2) :]

        curr_model.save(opt.save_dir)
        curr_model.clear_map()
        dfs_tracker.print_stack_info()
        pass_all, failed_cases = evaluate(opt, v, opt.save_dir)
        print(f"Iteration: {iter_idx}, pass_all: {pass_all}, failed_cases: {len(failed_cases)}")
        print(f"Failed cases: {failed_cases}")
        if len(failed_cases) < best_failed:
            best_failed = len(failed_cases)
            print(f"Save best model: {opt.save_dir}_{iter_idx}_best")
            curr_model.save(opt.save_dir + f"_{iter_idx}_best")

        if pass_all:
            print("All cases passed")
            failed_cases = range(len(all_combs))


if __name__ == "__main__":
    main()
