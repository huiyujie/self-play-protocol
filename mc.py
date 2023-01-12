import copy

import numpy as np
from collections import defaultdict

import plotting
from ErrorAgent import ErrorAgent
from SelfEnv_2round import SelfEnv_2round
from SelfEnv_2round_4digits import SelfEnv_2round_4digits
from SelfEnv_2round_4digits_EA import SelfEnv_2round_4digits_EA
from inference import inference_specific, inference_all, inference_random


def make_epsilon_greedy_policy(Q, epsilon, nA, players=3):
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
        A = np.ones((players, nA), dtype=float) * epsilon / nA
        for i in range(len(obs)):
            best_action = np.argmax(Q[obs[i]])
            A[i][best_action] += (1.0 - epsilon)
        return A

    return multi_policy_fn

def def_value():
    return np.random.rand(3)

def mc_control_epsilon_greedy(env, num_episodes, returns=None, checkpoint=None, discount_factor=0.9, epsilon=0.1):
    """
    Monte Carlo Control using Epsilon-Greedy policies.
    Finds an optimal epsilon-greedy policy.

    Args:
        env: OpenAI gym environment.
        num_episodes: Number of episodes to sample.
        checkpoint: Trained Q table if exists
        discount_factor: Gamma discount factor.
        epsilon: Chance the sample a random action. Float betwen 0 and 1.

    Returns:
        A tuple (Q, policy).
        Q is a dictionary mapping state -> action values.
        policy is a function that takes an observation as an argument and returns
        action probabilities
    """

    # Keeps track of sum and count of returns for each state
    # to calculate an average. We could use an array to save all
    # returns (like in the book) but that's memory inefficient.
    if returns:
        returns_sum = returns["sum"]
        returns_count = returns["count"]
    else:
        returns_sum = defaultdict(float)
        returns_count = defaultdict(float)

    # The final action-value function.
    # A nested dictionary that maps state -> (action -> action-value).
    if checkpoint:
        Q = checkpoint
    else:
        Q = defaultdict(def_value)

    # The policy we're following
    policy = make_epsilon_greedy_policy(Q, epsilon, env.action_space.n, env.players)

    # Keeps track of useful statistics
    stats = plotting.EpisodeStats(
        episode_lengths=np.zeros(num_episodes),
        episode_rewards=np.zeros((2, 3, num_episodes)))

    for i_episode in range(num_episodes):
        # Print out which episode we're on, useful for debugging.

        # Generate an episode.
        # An episode is an array of (state, action, reward) tuples
        episodes = [[] * env.players for i in range(env.players)]
        states, node_crash = env.reset()

        for t in range(100):
            action_probs = policy(states)
            actions = []
            sa = {}
            if env.current_round == 1:
                for i in range(env.players):
                    action = np.random.choice(np.arange(len(action_probs[i])), p=action_probs[i])
                    # Make sure same states have the same action
                    if states[i] in sa:
                        actions.append(sa[states[i]])
                    else:
                        sa[states[i]] = action
                        actions.append(action)
                if node_crash != -1: actions[node_crash] = 'x'
            elif env.current_round == 2:
                action = np.random.choice(np.arange(len(action_probs[0])), p=action_probs[0])
                actions = [action] * env.players
                if node_crash != -1: actions[node_crash] = 'x'

            next_state, rewards, done, _ = env.step(actions, states)

            for i in range(env.players):
                if i == node_crash:
                    continue
                episodes[i].append((states[i], actions[i], rewards[i]))

            # TD update
            for i in range(env.players):
                if i == node_crash: continue
                if len(next_state) == 0:
                    td_target = rewards[i]
                else:
                    best_next_action = np.argmax(next_state[i])
                    td_target = rewards[i] + discount_factor * Q[next_state[i]][best_next_action]
                td_delta = td_target - Q[states[i]][actions[i]]
                Q[states[i]][actions[i]] += 0.2 * td_delta

            if done:
                break
            states = next_state
        # Find all (state, action) pairs we've visited in this episode
        # We convert each state to a tuple so that we can use it as a dict key
        # for i in range(env.players):
        #     if i == node_crash: continue
        #     sa_in_episode = set([(x[0], x[1]) for x in episodes[i]])
        #     for state, action in sa_in_episode:
        #
        #         sa_pair = (state, action)
        #         if sa_pair not in returns_sum:
        #             returns_sum[sa_pair] = 0
        #             returns_count[sa_pair] = 0
        #         # Find the first occurance of the (state, action) pair in the episode
        #         first_occurence_idx = next(i for i, x in enumerate(episodes[i])
        #                                    if x[0] == state and x[1] == action)
        #         # Sum up all rewards since the first occurance
        #         G = sum([x[2] * (discount_factor ** j) for j, x in enumerate(episodes[i][first_occurence_idx:])])
        #         # Calculate average return for this state over all sampled episodes
        #         returns_sum[sa_pair] += G
        #         returns_count[sa_pair] += 1.0
        #         Q[state][action] = returns_sum[sa_pair] / returns_count[sa_pair]

    return Q, stats

if __name__ == '__main__':
    env = SelfEnv_2round_4digits(players=3)
    print(f"start training.")
    Q, stats = mc_control_epsilon_greedy(env, 10000, epsilon=0.5)
    print(f"finish training.")
    # plotting.plot_episodes_rewards(stats)
    print(f"start evaluation.")
    print(f"EVALUATE ON SPECIFIC")
    inference_specific(env, Q)
    print(f"finish evaluation")
