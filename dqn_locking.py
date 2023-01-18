from collections import defaultdict

import numpy as np

#from MetricLogger import MetricLogger
from SelfEnv_locking_NN import SelfEnv_locking_NN
from inference import inference_specific
from reward_locking import map_idx_to_action, Act, Status
from test_input import create_test_inputs_3playersNN
from utils import print_digit_information

import torch

def deep_q_learning(env:SelfEnv_locking_NN, num_episodes, discount_factor=0.9, epsilon=0.1):
    total_loss = 0.0
    steps = 0
    for i_episode in range(num_episodes):
        states = env.reset()
        while True:
            actions = []
            for i in range(env.players):
                act_idx = env.act(states[i], epsilon)
                actions.append(map_idx_to_action(act_idx))
            next_state, rewards, done, _ = env.step(actions, states)
            for i in range(env.players):
                env.cache(states[i], rewards[i], next_state[i], actions[i], done, env.num_finished)

            steps += 1

            if env.num_finished >= env.players:
                loss = env.learn(steps)
                total_loss += loss
            
            if done:
                break

            states = next_state

        if i_episode % 100 == 0:
            print(f"avg loss: {np.round(total_loss / steps, 5)}")
    env.save(num_episodes)
    return

def inference(env):
    settings = [0] * 3
    for s in settings:
        print("starting new testcase")
        timeout = 0
        states = env.reset()
        while True:
            actions = []
            for i in range(env.players):
                act_idx = env.act(states[i], 0)
                actions.append(map_idx_to_action(act_idx))
            next_state, rewards, done, _ = env.step(actions, states)
            print(f"states: {next_state}")
            print(f"node status: {env.node_status}")
            print(f"actions: {actions}")
            print(f"rewards: {rewards}")
            states = next_state
            if timeout > 10:
                done = True
                print("case timed out")
            timeout += 1
            if done:
                break

if __name__ == '__main__':
    #print_digit_information()
    env = SelfEnv_locking_NN(players=3, model="FC")
    print(env.net)
    # env.load("selfenvnet_3_FC_30000.chkpt")
    print(f"start training.")
    deep_q_learning(env, 1000, epsilon=0.5)
    print(f"finish training.")
    print(f"start evaluation.")
    print(f"EVALUATE ON SPECIFIC")
    # env.load("3players_25000.chkpt")
    inference(env)
    print(f"finish evaluation")
