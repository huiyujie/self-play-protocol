from collections import defaultdict

import numpy as np

#from MetricLogger import MetricLogger
from SelfEnv_locking_NN import SelfEnv_locking_NN
from inference import inference_specific
from reward_locking import map_idx_to_action, Act, Status
from test_input import create_test_inputs_3playersNN
from utils import print_digit_information

import torch

def deep_q_learning(env:SelfEnv_locking_NN, num_episodes, train_size_limit, discount_factor=0.9, epsilon=0.1):
    total_loss = 0.0
    steps = 0
    training_set = set()
    for i_episode in range(num_episodes):
        states = env.reset()
        while True:
            actions = []
            for i in range(env.players):
                act_idx = env.act(states[i], epsilon)
                actions.append(map_idx_to_action(act_idx))
            next_state, rewards, done, _ = env.step(actions, states)

            steps += 1

            for i in range(env.players):

                if len(training_set) < train_size_limit:
                    training_set.add(str(states[i]))
                
                if len(training_set) < train_size_limit or str(states[i]) in training_set:
                    env.cache(states[i], rewards[i], next_state[i], actions[i], done)

            if done:
                if len(env.memory) > 0:
                    loss = env.learn(steps)
                    total_loss += loss
                break

            states = next_state

        if i_episode % 100 == 0:
            print(f"avg loss: {np.round(total_loss / steps, 5)}")
    env.save(num_episodes)
    return

def inference(env, num_cases=100):
    passed = 0
    for c in range(num_cases):
        print("starting new testcase")
        timeout = 0
        states = env.reset()
        print(f"initial states: {states}")
        while True:
            actions = []
            for i in range(env.players):
                act_idx = env.act(states[i], 0)
                actions.append(map_idx_to_action(act_idx))
            next_state, rewards, done, _ = env.step(actions, states)
            print(f"states: {next_state}")
            print(f"actions: {actions}")
            print(f"rewards: {rewards}")
            states = next_state
            if timeout > 10:
                done = True
                print("case timed out")
            timeout += 1
            if done:
                if sum(rewards) >= 0:
                    print("PASSED")
                    passed += 1
                break

    print(f"passed {passed}/{num_cases} randomly generated cases")

if __name__ == '__main__':
    #print_digit_information()
    env = SelfEnv_locking_NN(players=9, model="FC")
    print(env.net)
    # env.load("selfenvnet_3_FC_30000.chkpt")
    print(f"start training.")
    # For 3 nodes, take 5000 games with 128 neurons
    # For 3 nodes, take 3000 games with 256 neurons
    # For 3 nodes, take 1000 games with 512 neurons
    deep_q_learning(env, 500, 4000, epsilon=0.1)
    print(f"finish training.")
    print(f"start evaluation.")
    print(f"EVALUATE ON SPECIFIC")
    env.load("selfenvnet_9_FC_5000.chkpt")
    inference(env, num_cases=200)
    print(f"finish evaluation")
