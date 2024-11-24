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
from Database import Database
from Enviroment import EnvManager
from MCTS import MCTS
from model import AlphaNet
from utils import log, parse_arg
from action_freezer import ActionFreezer
from tensorflow.keras.models import Sequential
from informal_verifier import Verifier, informal_verify
from primary_backup.generate_combs import PBInfo, generate_all_combs

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
tf.get_logger().setLevel("ERROR")


def prepare_train_data(
    train_samples, env_mgr, model, actions, states, policies, reward
):
    assert len(states) == len(policies)
    for i in range(len(states)):
        np_state = np.array(states[i]).reshape(1, -1)
        value, _ = model.predict(np_state)
        value_target = np.squeeze(value)
        value_target[actions[i]] = reward
        train_samples.append((states[i], policies[i], value_target))
        if states[i] == [6, 7, 6, 7, 6, 7]:
            print(
                f"state: {states[i]}, action: {actions[i]}, policy: {policies[i]}, value_target: {value_target}"
            )


def self_play(opt, model):
    func = "self_play"
    players = opt.players
    train_samples = []
    for self_play_idx in range(100):
        env_mgr = EnvManager(players, opt.protocol)
        env_mgr.init()
        mcts = MCTS(model, players, env_mgr.get_crash_nodes())
        states = []
        policies = []
        actions = []
        while not env_mgr.is_done():
            action, pi_target = mcts.execute(env_mgr, 200)

            log(func, f"pi: {pi_target}")
            log(func, f"selected move, actions: {action}")
            for i in range(players):
                if i in env_mgr.get_alive_nodes():
                    states.append(env_mgr.get_env(i).states)
                    policies.append(pi_target[i])
                    actions.append(action[i])
            env_mgr.step(action)
            mcts.update_tree(env_mgr, action)
        mcts.visualize_tree(mcts.root, 0)
        rewards = env_mgr.get_rewards()
        log(func, f"rewards: {rewards}")
        prepare_train_data(
            train_samples, env_mgr, model, actions, states, policies, rewards
        )
        log(func, f"train_samples: {train_samples}")
        if self_play_idx == 5:
            exit()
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
    curr_model = AlphaNet(opt.players * 2, 4)

    # Generate all inputs
    all_combs: List[PBInfo] = generate_all_combs(opt.players, opt.rounds)

    # Init verifier
    freezer = ActionFreezer(opt.protocol, enable_freeze=opt.freeze)
    v = Verifier(1, all_combs, freezer)
    for iter_idx in range(30):
        train_data = self_play(opt, curr_model)
        curr_model.train(train_data, 1)

        sample_prediction(curr_model)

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
