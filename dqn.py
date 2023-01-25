from collections import defaultdict

import numpy as np

from SelfEnv_NN import SelfEnv_NN
from inference import inference_specific
from reward import map_idx_to_action, Act, Stat, map_action_to_idx
from test_input import create_test_inputs_3playersNN
from utils import print_digit_information

import torch

def deep_q_learning(env:SelfEnv_NN, num_episodes, discount_factor=0.9, epsilon=0.1):
    total_loss = 0.0
    steps = 0
    cur_episilon = epsilon
    for i_episode in range(num_episodes):
        states = env.reset()
        prev_states = states
        while True:
            actions = []
            action_indices = []
            sa = defaultdict()
            for i in range(env.players):
                if i in env.crash_nodes:
                    actions.append(float(Act.Lost.value))
                    continue
                s = env.pad_input_state(states[i], i)
                # s = states[i]
                act_idx = env.act(s, cur_episilon, env.current_round)

                action = map_idx_to_action(act_idx)
                # Make sure same states have the same action
                if str(states[i]) in sa:
                    actions.append(sa[str(states[i])])
                else:
                    sa[str(states[i])] = action
                    actions.append(action)

            for i in range(env.players):
                if i in env.crash_nodes:action_indices.append(float(Act.Lost.value))
                else: action_indices.append(map_action_to_idx(actions[i]))

            next_state, rewards, done, _ = env.step(actions, states)

            # for i in range(env.players):
            #     if i in env.crash_nodes: continue
            #     s = env.pad_input_state(states[i], i)
            #     # s = states[i]
            #     env.cache(s, rewards[i], next_state[i], action_indices[i], done, env.current_round)

            steps += 1

            if env.current_round == 2:
                for i in range(env.players):
                    if i in env.crash_nodes: continue
                    env.cache(env.pad_input_state(prev_states[i], i), rewards[i]*discount_factor, next_state[i],
                              map_action_to_idx(env.prev_action[i]), False, 1)
                    env.cache(states[i], rewards[i], next_state[i], action_indices[i], True, 2)

                loss = env.learn(steps)
                total_loss += loss
            env.current_round += 1
            if done:
                break

            states = next_state

        if i_episode % 1000 == 0:
            print(f"ep {i_episode}, avg loss: {np.round(total_loss / steps, 5)}")
        if i_episode % 1e4 == 0:
            cur_episilon = epsilon - i_episode // 1e4 * 0.1
    env.save(num_episodes)
    return

def inference(env):
    settings = create_test_inputs_3playersNN()
    failed = 0
    for s in range(500):
        states = env.reset()
        # env.set_states(s.initial_states, s.node_crash)
        # states = s.states
        while True:
            actions = []
            for i in range(env.players):
                if i in env.crash_nodes:
                    actions.append(float(Act.Lost.value))
                    continue
                s = env.pad_input_state(states[i], i)
                # s = states[i]
                act_idx = env.act(s, 0, env.current_round)
                actions.append(map_idx_to_action(act_idx))

            next_state, rewards, done, _ = env.step(actions, states, True)
            if any(s < 0 for s in rewards):
                failed += 1
                print(f"states: {states}")
                for i in range(env.players):
                    if i in env.crash_nodes: continue
                    s = env.pad_input_state(states[i], i)
                    input = torch.tensor(s, device=env.device)
                    action_values = env.net(input, model="online", round=env.current_round)
                    print(action_values)
                print(f"next states: {next_state}")
                print(f"actions: {actions}")
                print(f"rewards: {rewards}")
                print(f"final decision: {env.final_decision}")
            env.current_round += 1
            states = next_state
            if done:
                break
    print(f"FAILED: {failed}")
if __name__ == '__main__':
    print_digit_information()
    env = SelfEnv_NN(players=3, model="FC")
    print(env.net)
    env.load("3p_FC_v2.chkpt")
    print(f"start training.")
    # deep_q_learning(env, 20000, epsilon=0.5)
    print(f"finish training.")
    print(f"start evaluation.")
    print(f"EVALUATE ON SPECIFIC")
    # env.check_all_commits()
    inference(env)
    print(f"finish evaluation")
