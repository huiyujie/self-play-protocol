from collections import defaultdict

import numpy as np
import gym
from gym import Env, spaces
import itertools
import matplotlib
import plotting
import sys

from utils import construct_bits_string

matplotlib.style.use('ggplot')

from SelfEnv_1round import SelfEnv_1round
from SelfEnv_2round import SelfEnv_2round

# From https://github.com/dennybritz/reinforcement-learning/blob/master/TD/Q-Learning%20Solution.ipynb
def make_epsilon_greedy_policy(Q, epsilon, nA):
    """
    Creates an epsilon-greedy policy based on a given Q-function and epsilon.

    Args:
        Q: A dictionary that maps from state -> action-values.
            Each value is a numpy array of length nA (see below)
        epsilon: The probability to select a random action. Float between 0 and 1.
        nA: Number of actions in the environment.

    Returns:
        A function that takes the observation as an argument and returns
        the probabilities for each action in the form of a numpy array of length nA.

    """

    def policy_fn(observation):
        A = np.ones(nA, dtype=float) * epsilon / nA
        best_action = np.argmax(Q[observation])
        A[best_action] += (1.0 - epsilon)
        return A

    # Take multiple observations a time and return actions
    def multi_policy_fn(obs):
        A = np.ones((3, nA), dtype=float) * epsilon / nA
        for i in range(len(obs)):
            best_action = np.argmax(Q[obs[i]])
            A[i][best_action] += (1.0 - epsilon)
        return A

    return multi_policy_fn

def inference(env, Q):
    for i in range(1):
        states, _ = env.reset()
        done = False
        states = ["111", "111", "222"]
        env.set_state([1, 1, 1])
        while not done:
            # state = env.get_state()
            print(f"#{env.current_round} round states: {states}")
            action = [np.argmax(Q[states[i]]) for i in range(3)]
            print(f"action to do: {action}")
            next_state, reward, done, _ = env.step(action, states)
            print(f"reward: {reward}")
            states = next_state

def q_learning(env, num_episodes, discount_factor=1.0, alpha=0.5, epsilon=0.1):
    """
    Q-Learning algorithm: Off-policy TD control. Finds the optimal greedy policy
    while following an epsilon-greedy policy

    Args:
        env: OpenAI environment.
        num_episodes: Number of episodes to run for.
        discount_factor: Gamma discount factor.
        alpha: TD learning rate.
        epsilon: Chance to sample a random action. Float between 0 and 1.

    Returns:
        A tuple (Q, episode_lengths).
        Q is the optimal action-value function, a dictionary mapping state -> action values.
        stats is an EpisodeStats object with two numpy arrays for episode_lengths and episode_rewards.
    """

    # The final action-value function.
    # A nested dictionary that maps state -> (action -> action-value).
    Q = defaultdict(lambda: np.zeros(env.action_space.n))

    # Keeps track of useful statistics
    stats = plotting.EpisodeStats(
        episode_lengths=np.zeros(num_episodes),
        episode_rewards=np.zeros(num_episodes))

    # The policy we're following
    policy = make_epsilon_greedy_policy(Q, epsilon, env.action_space.n)

    for i_episode in range(num_episodes):
        # Print out which episode we're on, useful for debugging.
        # if (i_episode + 1) % 100 == 0:
        #     print("\rEpisode {}/{}.".format(i_episode + 1, num_episodes), end="")
            # sys.stdout.flush()

        # Reset the environment and pick the first action
        states, node_crash = env.reset()
        # One step in the environment
        # total_reward = 0.0
        for t in itertools.count():

            # Take a step
            action_probs = policy(states)
            actions = []
            for i in range(3):
                action = np.random.choice(np.arange(len(action_probs[i])), p=action_probs[i])
                actions.append(action)

            next_state, rewards, done, _ = env.step(actions, states)



            # TD Update
            n = (node_crash + 1) % 3  # Make sure not using crashed nodes' meaningless reward
            if done:
                td_target = rewards[n]
                td_delta = td_target - Q[states[n]][actions[n]]
                Q[states[n]][actions[n]] += alpha * td_delta
            else:
                best_next_action = np.argmax(Q[next_state[n]])
                for i in range(3):
                    td_target = rewards[i] + discount_factor * Q[next_state[n]][best_next_action]
                    # td_target = rewards[i]
                    td_delta = td_target - Q[states[i]][actions[i]]
                    Q[states[i]][actions[i]] += alpha * td_delta
            # Update statistics
            stats.episode_rewards[i_episode] += rewards[n]
            stats.episode_lengths[i_episode] = t
            if done:
                break

            states = next_state

    return Q, stats


if __name__ == '__main__':
    env = SelfEnv_2round()
    Q, stats = q_learning(env, 5000)
    print(Q)
    # plotting.plot_episode_stats(stats)
    inference(env, Q)

