import sys
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
from typing import List

# Add the project root directory to sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
print(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import tensorflow as tf
import random
import numpy as np
from Enviroment import EnvManager
from MCTS import MCTS
from model import AlphaNet
from utils import log, parse_arg
from primary_backup.State import State
from action_freezer import ActionFreezer
from informal_verifier import Verifier, informal_verify
from primary_backup.generate_combs import PBInfo, generate_all_combs

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
tf.get_logger().setLevel("ERROR")


def prepare_train_data(
    train_samples, env_mgr, model, actions, states, policies, rewards
):
    func = "prepare_train_data"
    assert len(states) == len(policies)
    assert len(states[0]) == len(actions[0])
    for round in range(len(states)):
        for i in range(len(states[round])):
            if actions[round][i] is State.Lost.value:
                continue
            np_state = np.array(states[round][i]).reshape(1, -1)
            value, _ = model.predict(np_state)
            value_target = np.squeeze(value)
            value_target[actions[round][i]] = rewards[i]
            train_samples.append((states[round][i], policies[round][i], value_target))
            print(f"Training target. state: {states[round][i]}, policy: {policies[round][i]}, value: {value_target}")
            log(
                func,
                1,
                f"Store train sample: {states[round][i]}, {policies[round][i]}, {value_target}",
            )


def self_play(opt, model):
    func = "self_play"
    players = opt.players
    train_samples = []
    for self_play_idx in range(10):
        env_mgr = EnvManager(players, opt.protocol)
        env_mgr.init()
        mcts = MCTS(model, players, env_mgr.get_crash_nodes())
        states = [[] for _ in range(opt.rounds)]
        policies = [[] for _ in range(opt.rounds)]
        actions = [[] for _ in range(opt.rounds)]
        while not env_mgr.is_done():
            current_round = env_mgr.get_zero_based_round()
            action, pi_target = mcts.execute(env_mgr, 400)

            log(func, 1, f"selected move, actions: {action}")
            for i in range(players):
                states[current_round].append(env_mgr.get_states(i))
                policies[current_round].append(pi_target[i])
                actions[current_round].append(action[i])
            env_mgr.step(action)
            if env_mgr.is_done():
                break
            mcts.update_tree(env_mgr, action)
        env_mgr.print_current_states()
        mcts.visualize_tree(mcts.root, 0)
        rewards = env_mgr.get_rewards()
        log(func, 1, f"rewards: {rewards}")
        prepare_train_data(
            train_samples, env_mgr, model, actions, states, policies, rewards
        )
    return train_samples


def evaluate(opt, verifier):
    all_combs_id = range(len(verifier.all_combs))
    pass_all, failed_cases = informal_verify(
        opt,
        opt.save_dir,
        verifier,
        verifier.all_combs,
        all_combs_id,
        verifier.num_process,
        is_testall=True,
        is_log=False,
    )
    return pass_all, failed_cases


def simple_training_test(model):
    values = [0, 1, 2, 3, 4, 5, 6]
    train_samples = []
    for i in range(200):
        np_state = np.random.choice(values, size=6).reshape(1, -1)
        value, _ = model.predict(np_state)
        value_target = np.squeeze(value)
        value_target[0] = 10
        value_target[3] = -100
        train_samples.append(
            (list(np.squeeze(np_state)), list(np.random.rand(4)), value_target)
        )

    model.train(train_samples, 10)

    idx = random.choice(range(len(train_samples)))
    state, policy, value = train_samples[idx]
    np_state = np.array(state).reshape(1, -1)
    value, policy = model.predict(np_state)
    print(f"state: {state}, predicted policy: {policy}, predicted value: {value}")


def sample_prediction(model):
    np_state = np.array([6, 7, 6, 7, 6, 7]).reshape(1, -1)
    value, policy = model.predict(np_state)
    print(f"predicted policy: {policy}, predicted value: {value}")


def main():
    opt = parse_arg()
    print(opt)

    # Init model
    curr_model = AlphaNet(opt.players * 2 + 1, 4)
    if opt.load_dir:
        curr_model.load(opt.load_dir)

    # Generate all inputs
    all_combs: List[PBInfo] = generate_all_combs(opt.players, opt.rounds)

    # Init verifier
    freezer = ActionFreezer(opt.protocol, enable_freeze=opt.freeze)
    v = Verifier(1, all_combs, freezer)
    for iter_idx in range(500):
        if iter_idx % 10 == 0:
            print(f"Iteration: {iter_idx}")
        train_data = self_play(opt, curr_model)
        curr_model.train(train_data, 10)
        train_data.clear()
        # sample_prediction(curr_model)

        curr_model.save(opt.save_dir)
        pass_all, failed_cases = evaluate(opt, v)
        print(
            f"Iteration: {iter_idx}, pass_all: {pass_all}, failed_cases: {len(failed_cases)}"
        )
        if pass_all:
            print("All cases passed")
            break


if __name__ == "__main__":
    main()
