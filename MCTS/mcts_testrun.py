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
from fix_logic import fix, fix_specific, unfix
from util import softmax
from model import AlphaNet
from utils import hash_observation, log, parse_arg
from primary_backup.State import State
from action_freezer import ActionFreezer
from informal_verifier import Verifier, informal_verify
from StateActionTracker import StateActionStack
from generate_combs import Info, generate_all_combs, generate_all_combs_nocrash

np.set_printoptions(precision=3, suppress=True)

def main():
    opt = parse_arg()
    print(opt)

    # Init model
    input_size = opt.players * 2 + 1 if opt.history else opt.players + 1
    if opt.protocol == "primary_backup":
        curr_model = AlphaNet(input_size, 4)
    elif opt.protocol == "distributed_locking":
        curr_model = AlphaNet(opt.players + 1, 2)
    elif opt.protocol == "atomic_commit":
        curr_model = AlphaNet(input_size, 3)

    # Generate all inputs
    if opt.protocol == "primary_backup" or opt.protocol == "atomic_commit":
        all_combs: List[Info] = generate_all_combs(opt.players, opt.rounds)
    else:
        all_combs: List[Info] = generate_all_combs_nocrash(opt.players, opt.rounds)

    # Init StateActionStack
    dfs_tracker = StateActionStack()

    # Load existing model
    if opt.load_dir:
        curr_model.load(opt.load_dir)
    random.seed(15)

    players = opt.players
    env_mgr = EnvManager(players, opt.protocol, opt.rounds, opt.history)
    StateClass = import_states(opt.protocol)
    setting = all_combs[opt.test_id]
    env_mgr.init(setting)
    init_key = env_mgr.construct_crash_key()
    mcts = MCTS(curr_model, players, init_key, opt.protocol)
    while not env_mgr.is_done():
        action, pi_target = mcts.execute(env_mgr, dfs_tracker, 500)
        mcts.visualize_tree(mcts.root, 0)
        for i in range(players):
            if action[i] == StateClass.Lost.value:
                continue
            policy_output = softmax(np.squeeze(curr_model.predict_policy(env_mgr.get_states(i))))
            print(f"state: {env_mgr.get_states(i)}, policy: {pi_target[i]}, value_target: {policy_output}")
        env_mgr.step(action, setting)
        if env_mgr.is_done():
            break
        mcts.update_tree(env_mgr, action)
        
        break
    rewards = env_mgr.get_rewards()
    print("Final rewards: ", rewards)


if __name__ == "__main__":
    main()