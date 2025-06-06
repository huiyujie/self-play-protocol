import sys
import os
import time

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
from import_functions import get_action_space, import_states
from Enviroment import EnvManager
from MCTS import MCTS
from fix_logic import fix_specific, select_candidate_to_fix, store_candidates, unfix
from util import extract_critical_settings, get_input_dim, softmax
from model import AlphaNet
from utils import hash_observation, log, parse_arg
from primary_backup.State import State
from action_freezer import ActionFreezer
from informal_verifier import Verifier, informal_verify
from StateActionTracker import StateActionStack
from generate_combs import Info, generate_all_combs, generate_all_combs_nocrash

# os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
# tf.get_logger().setLevel("ERROR")

np.set_printoptions(precision=3, suppress=True)
stack_info_1 = """
[STACK INFO] Current State Stack (Top -> Bottom):
  - State [0, 5, 5, 5, 5]
    - Unexplored Actions: {2}
    - Explored Actions: set()
    - Fixing Action: 2
  - State [1, 2, 2, 2, 2]
    - Unexplored Actions: {2}
    - Explored Actions: set()
    - Fixing Action: 2
  - State [2, 2, 2, 2, 2]
    - Unexplored Actions: {0}
    - Explored Actions: set()
    - Fixing Action: 0
[END OF STACK INFO]
"""

stack_info_2 = """
[STACK INFO] Current State Stack (Top -> Bottom):
  - State [0, 4, 4, 4, 5]
    - Unexplored Actions: {2}
    - Explored Actions: set()
    - Fixing Action: 2
  - State [1, 4, 4, 4, 2]
    - Unexplored Actions: {2}
    - Explored Actions: set()
    - Fixing Action: 2
  - State [2, 4, 4, 4, 2]
    - Unexplored Actions: {0}
    - Explored Actions: set()
    - Fixing Action: 0
[END OF STACK INFO]
"""


def sample_settings(fixed_ids, failed_ids, all_combs):
    """
    Chooses one setting based on:
      40% from fixed_ids
      40% from failed_ids
      20% random from all_combs
    """
    r = random.random()
    total_ids = list(range(len(all_combs)))

    if r < 0.4:
        # 50%: pick from fixed_ids
        pool = list(fixed_ids)
        label = "fixed_ids"
    elif r < 0.8:
        # next 30%: pick from failed_ids
        pool = list(failed_ids)
        label = "failed_ids"
    else:
        # last 20%: pick from all_combs
        pool = total_ids
        label = "all_combs"

    if not pool:
        # fallback to all_combs if selected pool is empty
        pool = total_ids

    setting_id = random.choice(pool)
    print(f"pick setting from {label}, setting_id: {setting_id}")

    return setting_id, all_combs[setting_id]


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
def self_play(
    opt, model, dfs_tracker: StateActionStack, value_buffer, policy_buffer, all_combs, failed_id, is_fix=False
):
    func = "self_play"
    players = opt.players
    env_mgr = EnvManager(players, opt.protocol, opt.rounds, opt.history, opt.encode_id)
    candidates = []
    fixed = False  # Whether an action is fixed for one state
    unfixed = False  # Whether an action is unfixed for one state
    StateClass = import_states(opt.protocol)

    for self_play_idx in range(50):
        store_data = False  # Whether to store data in this simulation for training
        setting_id, setting = sample_settings(list(dfs_tracker.get_all_ids_for_fixed_states()), failed_id, all_combs)
        if setting_id in failed_id:
            store_data = True
        env_mgr.init(setting)
        init_key = env_mgr.construct_crash_key(setting.get_crash_info(0))
        mcts = MCTS(model, players, setting.get_crash_info(0), init_key, opt.protocol)
        reached_states = []
        states = [[] for _ in range(opt.rounds)]
        policies = [[] for _ in range(opt.rounds)]
        actions = [[] for _ in range(opt.rounds)]
        while not env_mgr.is_done():
            current_round = env_mgr.get_zero_based_round()
            action, pi_target = mcts.execute(env_mgr, dfs_tracker)

            log(func, 1, f"selected move, actions: {action}")
            for i in range(players):
                if not env_mgr.is_crash(i):
                    if dfs_tracker.is_fixed(env_mgr.get_states(i)):
                        dfs_tracker.record_state(env_mgr.get_states(i), setting_id)
                        store_data = True
                    reached_states.append(env_mgr.get_states(i))
                states[current_round].append(env_mgr.get_states(i))
                policies[current_round].append(pi_target[i])
                actions[current_round].append(action[i])
            env_mgr.step(action, setting.get_crash_info(current_round + 1))
            if env_mgr.is_done():
                break
            mcts.update_tree(env_mgr, action, setting.get_crash_info(current_round + 1))
        dfs_tracker.update_record(setting_id, reached_states)
        env_mgr.print_current_states()
        if opt.debug:
            mcts.visualize_tree(mcts.root, 0)
        rewards = env_mgr.get_rewards()
        # Fix action for simulation
        if is_fix:
            store_candidates(
                opt.rounds,
                dfs_tracker,
                players,
                states,
                policies,
                actions,
                StateClass.Lost.value,
                setting_id,
                candidates,
            )

        if any(r < 0 for r in rewards):
            unfixed = unfix(opt.rounds, dfs_tracker, players, states, rewards, actions, StateClass.Lost.value)
            if unfixed:
                print("[FIXING LOGIC TRIGGERED]: unfix")

        log(func, 1, f"rewards: {rewards}")
        # if store_data or dfs_tracker.latest_key() is None:
        if store_data or dfs_tracker.is_empty():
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
    if is_fix:
        fixed = select_candidate_to_fix(candidates, dfs_tracker)
        if fixed:
            print("[FIXING LOGIC TRIGGERED]: fix")
    return fixed or unfixed


def evaluate(opt, verifier, input_dim, model_path, eval_combs):
    pass_all, failed_cases = informal_verify(
        opt,
        model_path,
        input_dim,
        verifier,
        verifier.all_combs,
        eval_combs,
        verifier.num_process,
        is_testall=True,
        is_log=False,
    )
    return pass_all, failed_cases


def main():
    opt = parse_arg()
    print(opt)

    # Init model
    input_dim = get_input_dim(opt)
    curr_model = AlphaNet(input_dim, get_action_space(opt.protocol))

    # Generate all inputs
    if opt.protocol == "primary_backup" or opt.protocol == "atomic_commit":
        all_combs: List[Info] = generate_all_combs(opt.players, opt.rounds)
    else:
        all_combs: List[Info] = generate_all_combs_nocrash(opt.players, opt.rounds)

    # Init verifier
    freezer = ActionFreezer(opt.protocol, enable_freeze=opt.freeze)
    v = Verifier(16, all_combs, freezer)

    # Init StateActionStack
    start_setting_id = None
    version = stack_info_2
    dfs_tracker = StateActionStack()
    dfs_tracker.load_from_stack_info(version)
    if version == stack_info_1:
        start_setting_id = 0
    elif version == stack_info_2:
        start_setting_id = 5441
    dfs_tracker.lock_all_states(start_setting_id)
    value_buffer = []
    policy_buffer = []
    buffer_size = 1000
    best_failed = len(all_combs)
    need_to_unfix_cnt = 0
    iter_idx = 0

    # Load existing model
    if opt.load_dir:
        curr_model.load(opt.load_dir)
        _, failed_cases = evaluate(opt, v, input_dim, opt.load_dir, range(len(all_combs)))
        best_failed = len(failed_cases)
    else:
        failed_cases = range(len(all_combs))

    seed = 19970127
    random.seed(seed)
    print(f"random seed: {seed}")

    while len(failed_cases) > 0:
        if iter_idx == opt.pre_train:
            policy_buffer.clear()
            value_buffer.clear()
        is_fix = opt.fix and (iter_idx % opt.interval == 0) and iter_idx >= opt.pre_train
        ret = self_play(
            opt, curr_model, dfs_tracker, value_buffer, policy_buffer, all_combs, failed_cases, is_fix=is_fix
        )
        if ret:
            dfs_tracker.print_stack_info()
            print(f"Save fix model: {opt.save_dir}_{iter_idx}_fix")
            curr_model.save(opt.save_dir + f"_{iter_idx}_fix")
        print(f"Current value buffer size: {len(value_buffer)}, policy buffer size: {len(policy_buffer)}")
        curr_model.train(value_buffer, policy_buffer, 10)
        if len(value_buffer) > buffer_size:
            value_buffer = value_buffer[-int(buffer_size / 2) :]
        if len(policy_buffer) > buffer_size:
            policy_buffer = policy_buffer[-int(buffer_size / 2) :]

        curr_model.save(opt.save_dir)
        curr_model.clear_map()

        ## Evaluate updated model
        s = time.time()
        # step-1: evaluate failed cases from previous iteration, if passed all then evaluate the rest cases
        pass_all_failed, failed_cases = evaluate(opt, v, input_dim, opt.save_dir, failed_cases)
        # step-2: evaluate all cases (remaining cases)
        if pass_all_failed:
            print("pass all previous failed cases")
            pass_all, failed_cases = evaluate(opt, v, input_dim, opt.save_dir, range(len(all_combs)))

            if len(failed_cases) < best_failed:
                best_failed = len(failed_cases)
                print(f"Save best model: {opt.save_dir}_{iter_idx}_best")
                curr_model.save(opt.save_dir + f"_{iter_idx}_best")

            print(f"Iteration: {iter_idx}, failed_cases: {len(failed_cases)}")

            if len(failed_cases) <= 20:
                print(f"Failed cases: {failed_cases}")

            if pass_all:
                print("All cases passed")
                failed_cases = range(len(all_combs))
        else:
            print(f"Iteration: {iter_idx}, remaining: {len(failed_cases)}")
        e = time.time()
        print(f"evaluation time: {e - s} seconds")

        iter_idx += 1


if __name__ == "__main__":
    main()
