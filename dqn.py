from collections import defaultdict

import numpy as np

from MetricLogger import MetricLogger
from SelfEnv_NN import SelfEnv_NN
from inference import inference_specific
from reward import map_idx_to_action, Act, Stat
from test_input import create_test_inputs_3playersNN
from utils import print_digit_information

import torch

def deep_q_learning(env:SelfEnv_NN, num_episodes, discount_factor=0.9, epsilon=0.1):
    total_loss = 0.0
    steps = 0
    for i_episode in range(num_episodes):
        states, node_crash = env.reset()
        while True:
            actions = []
            sa = defaultdict()
            if env.current_round == 1:
                for i in range(env.players):
                    s = env.pad_input_state(states[i], i)
                    act_idx = env.act(s, epsilon, env.current_round)
                    action = map_idx_to_action(act_idx)
                    # Make sure same states have the same action
                    if str(states[i]) in sa:
                        actions.append(sa[str(states[i])])
                    else:
                        sa[str(states[i])] = action
                        actions.append(action)
                if node_crash != -1: actions[node_crash] = float(Act.Lost.value)
            elif env.current_round == 2:
                act_idx = env.act(states[0], epsilon, env.current_round) #The inputs of 2nd round are the same
                actions = [map_idx_to_action(act_idx)] * env.players
                if node_crash != -1: actions[node_crash] = float(Act.Lost.value)
            next_state, rewards, done, _ = env.step(actions, states)

            for i in range(env.players):
                if i == node_crash: continue
                s = env.pad_input_state(states[i], i)
                env.cache(s, rewards[i], next_state[i], actions[i], done, env.current_round)

            steps += 1

            if env.current_round == 2:
                loss = env.learn(steps)
                total_loss += loss
            env.current_round += 1
            if done:
                break

            states = next_state

        if i_episode % 100 == 0:
            print(f"avg loss: {np.round(total_loss / steps, 5)}")
    env.save(num_episodes)
    return

def inference(env):
    settings = create_test_inputs_3playersNN()

    for s in settings:
        states, node_crash = env.reset()
        env.set_states(s.initial_states, s.node_crash)
        states = s.states
        for i in range(env.players):
            states[i].append(float(states[i].count(Stat.Abort.value)))
            states[i].append(float(states[i].count(Stat.Lost.value)))
        while True:
            actions = []
            for i in range(env.players):
                s = env.pad_input_state(states[i], i)
                # s = states[i]
                act_idx = env.act(s, 0, env.current_round)
                input = torch.tensor(s, device=env.device)
                action_values = env.net(input, model="online")
                print(action_values)
                actions.append(map_idx_to_action(act_idx))
            if env.node_crash != -1: actions[env.node_crash] = float(Act.Lost.value)
            next_state, rewards, done, _ = env.step(actions, states)
            env.current_round += 1
            print(f"states: {states}")
            print(f"actions: {actions}")
            print(f"rewards: {rewards}")
            states = next_state
            if done:
                break

if __name__ == '__main__':
    print_digit_information()
    env = SelfEnv_NN(players=3, model="FC")
    print(env.net)
    # env.load("selfenvnet_3_FC_30000.chkpt")
    print(f"start training.")
    deep_q_learning(env, 70000, epsilon=0.5)
    print(f"finish training.")
    print(f"start evaluation.")
    print(f"EVALUATE ON SPECIFIC")
    # env.load("3players_25000.chkpt")
    inference(env)
    print(f"finish evaluation")
