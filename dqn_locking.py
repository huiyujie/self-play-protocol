from collections import defaultdict

import numpy as np

#from MetricLogger import MetricLogger
from SelfEnv_locking_NN import SelfEnv_locking_NN
from inference import inference_specific
from reward_locking import map_idx_to_action, Act, Status
from test_input import create_test_inputs_3playersNN
from utils import print_digit_information

import torch

def deep_q_learning(env:SelfEnv_locking_NN, num_episodes, epsilon_decay, train_size_limit, discount_factor=0.9, epsilon=0.1):
    total_loss = 0.0
    total_rewards = 0.0
    steps = 0
    training_set = set()
    cur_epsilon = epsilon
    for i_episode in range(1, num_episodes):
        states = env.reset()
        while True:
            actions = []
            for i in range(env.players):
                act_idx = env.act(states[i], cur_epsilon, env.current_round)
                actions.append(map_idx_to_action(act_idx))

            next_state, rewards, done, _ = env.step(actions, states)
            total_rewards += sum(rewards)/env.players
            steps += 1

            for i in range(env.players):
                
                if train_size_limit == 0:
                    env.cache(states[i], rewards[i]*discount_factor, next_state[i], actions[i], done, env.current_round)
                else:
                    if len(training_set) < train_size_limit:
                        training_set.add(str(states[i]))
                
                    if len(training_set) < train_size_limit or str(states[i]) in training_set:
                        env.cache(states[i], rewards[i]*discount_factor, next_state[i], actions[i], done, env.current_round)

            if done or env.current_round > 10:
                if len(env.memory) > 0:
                    loss = env.learn(steps)
                    total_loss += loss
                break
            
            env.current_round += 1
            states = next_state
        if i_episode % 100 == 0:
            print(f"ep {i_episode}, avg loss: {np.round(total_loss / i_episode, 5)}, "
                  f"avg rewards: {np.round(total_rewards / i_episode, 5)}")
            print(f"training set size: {len(training_set)}")
            print(f"current epsilon: {cur_epsilon}")
            total_loss = 0.
            total_rewards = 0.
        
        if i_episode % epsilon_decay == 0:
            cur_epsilon = 0.05 if cur_epsilon <= 0.05 else epsilon - i_episode // epsilon_decay * 0.1

    env.save(num_episodes)
    return

def inference(env, num_cases=100):
    passed = 0
    for c in range(num_cases):
        print("starting new testcase")
        timeout = 0
        states = env.reset()
        nothing_to_do = all(e == Status.NoNeed.value for e in states[0][1:])
        print(nothing_to_do)
        print(f"initial states: {states}")
        while True:
            actions = []
            for i in range(env.players):
                act_idx = env.act(states[i], 0, env.current_round)
                actions.append(map_idx_to_action(act_idx))
            next_state, rewards, done, _ = env.step(actions, states)
            print(f"states: {next_state}")
            print(f"actions: {actions}")
            print(f"rewards: {rewards}")
            env.current_round += 1
            states = next_state
            if timeout > 10:
                done = True
                print("case timed out")
            timeout += 1
            if done or nothing_to_do:
                if sum(rewards) > 0 or nothing_to_do:
                    print("PASSED")
                    passed += 1
                else:
                    print("FAILED")

                break

    print(f"passed {passed}/{num_cases} randomly generated cases")

if __name__ == '__main__':
    #print_digit_information()
    env = SelfEnv_locking_NN(players=3, model="FC")
    print(env.net)
    # env.load("selfenvnet_3_FC_30000.chkpt")
    print(f"start training.")
    # For 3 nodes, take 5000 games with 128 neurons
    # For 3 nodes, take 3000 games with 256 neurons
    # For 3 nodes, take 1000 games with 512 neurons
    #deep_q_learning(env, 1000000, 1000, 0, epsilon=0.6)
    print(f"finish training.")
    print(f"start evaluation.")
    print(f"EVALUATE ON SPECIFIC")
    env.load("selfenvnet_3_FC_1000000.chkpt")
    inference(env, num_cases=200)
    print(f"finish evaluation")
