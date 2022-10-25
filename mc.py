import copy

import numpy as np
from collections import defaultdict

from SelfEnv_2round import SelfEnv_2round
from test_input import create_test_inputs, TestInput
from utils import construct_bits_string


def inference_one(env, Q, setting):
    reward = [0, 0, 0]
    states, _ = env.reset()
    done = False
    states = env.set_all(setting)
    # print("##########")
    # print(f"Initial state: {env.initial_states}")
    while not done:
        # print(f"#{env.current_round} round states: {states}")
        action = [np.argmax(Q[states[i]]) for i in range(3)]
        if env.node_crash != -1: action[env.node_crash] = 'x'
        # print(f"action to do: {action}")
        if env.node_crash != -1: action[env.node_crash] = 'x'
        next_state, reward, done, _ = env.step(action, states)
        # print(f"reward: {reward}")
        if any(i < 0 for i in reward):
            print(env.initial_states)
            print(reward)
            print(action)
            print(env.prev_action)
            print(states)
        states = next_state
        # print(reward)

def inference_all(env, Q):
    all_settings = []
    for i in range(8):
        states = list(construct_bits_string(i))

        initial_states = []
        for i in range(3):
            initial_states.append(copy.copy(states))

        # j defines crashed node
        for j in range(3):
            node_crash = j
            rest_nodes = [0, 1, 2]
            rest_nodes.remove(node_crash)
            # k defines message loss scenarios
            for k in range(4):
                tmp_initial_states = copy.deepcopy(initial_states)
                tmp_initial_states[node_crash].append("(x)")
                if k == 0: pass
                if k == 1 or k == 2: tmp_initial_states[rest_nodes[k-1]][node_crash] = 'x'
                if k == 3:
                    tmp_initial_states[rest_nodes[0]][node_crash] = 'x'
                    tmp_initial_states[rest_nodes[1]][node_crash] = 'x'

                t = TestInput([''.join(i) for i in tmp_initial_states], [int(n) for n in states], node_crash)
                all_settings.append(t)

        t = TestInput([''.join(i) for i in initial_states], [int(n) for n in states], -1)
        all_settings.append(t)

    for s in all_settings:
        inference_one(env, Q, s)

def inference(env, Q):
    tests = create_test_inputs()
    for test in tests:
        states, _ = env.reset()
        done = False
        states = env.set_all(test)
        print("##########")
        print(f"Initial state: {env.initial_states}")
        if env.node_crash != -1:
            print(f"Node[{env.node_crash}] crahsed")
        while not done:
            # state = env.get_state()
            print(f"#{env.current_round} round states: {states}")
            action = [np.argmax(Q[states[i]]) for i in range(3)]
            if env.node_crash != -1: action[env.node_crash] = 'x'
            print(f"action to do: {action}")
            next_state, reward, done, _ = env.step(action, states)
            print(f"reward: {reward}")
            states = next_state
    print("------------")
    print("RANDOM TEST")
    print("------------")
    iter = 10
    for i in range(iter):
        states, _ = env.reset()
        done = False
        print("##########")
        print(f"Initial state: {env.initial_states}")
        if env.node_crash != -1:
            print(f"Node[{env.node_crash}] crahsed")
        while not done:
            # state = env.get_state()
            print(f"#{env.current_round} round states: {states}")
            action = [np.argmax(Q[states[i]]) for i in range(3)]
            if env.node_crash != -1: action[env.node_crash] = 'x'
            print(f"action to do: {action}")
            next_state, reward, done, _ = env.step(action, states)
            print(f"reward: {reward}")
            states = next_state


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


def mc_control_epsilon_greedy(env, num_episodes, discount_factor=0.9, epsilon=0.1):
    """
    Monte Carlo Control using Epsilon-Greedy policies.
    Finds an optimal epsilon-greedy policy.

    Args:
        env: OpenAI gym environment.
        num_episodes: Number of episodes to sample.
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
    returns_sum = defaultdict(float)
    returns_count = defaultdict(float)

    # The final action-value function.
    # A nested dictionary that maps state -> (action -> action-value).
    Q = defaultdict(lambda: np.zeros(env.action_space.n))

    # The policy we're following
    policy = make_epsilon_greedy_policy(Q, epsilon, env.action_space.n)

    for i_episode in range(1, num_episodes + 1):
        # Print out which episode we're on, useful for debugging.

        # Generate an episode.
        # An episode is an array of (state, action, reward) tuples
        episodes = [[] * 3 for i in range(3)]
        states, node_crash = env.reset()

        for t in range(100):
            action_probs = policy(states)
            actions = []
            sa = {}
            if env.current_round == 1:
                for i in range(3):
                    action = np.random.choice(np.arange(len(action_probs[i])), p=action_probs[i])
                    if states[i] in sa:
                        actions.append(sa[states[i]])
                    else:
                        sa[states[i]] = action
                        actions.append(action)
            elif env.current_round == 2:
                action = np.random.choice(np.arange(len(action_probs[0])), p=action_probs[0])
                actions = [action, action, action]

            next_state, rewards, done, _ = env.step(actions, states)

            for i in range(3):
                if i == node_crash:
                    continue
                episodes[i].append((states[i], actions[i], rewards[i]))

            if done:
                break
            states = next_state
        # Find all (state, action) pairs we've visited in this episode
        # We convert each state to a tuple so that we can use it as a dict key
        for i in range(3):
            if i == node_crash: continue
            sa_in_episode = set([(x[0], x[1]) for x in episodes[i]])
            for state, action in sa_in_episode:

                sa_pair = (state, action)
                # Find the first occurance of the (state, action) pair in the episode
                first_occurence_idx = next(i for i, x in enumerate(episodes[i])
                                           if x[0] == state and x[1] == action)
                # Sum up all rewards since the first occurance
                G = sum([x[2] * (discount_factor ** j) for j, x in enumerate(episodes[i][first_occurence_idx:])])
                # Calculate average return for this state over all sampled episodes
                returns_sum[sa_pair] += G
                returns_count[sa_pair] += 1.0
                Q[state][action] = returns_sum[sa_pair] / returns_count[sa_pair]
        # for i in range(3):
        #     if i == node_crash: continue
        #     if "111" in episodes[i][0] and "111222111" in episodes[i][1]:
        #         if env.initial_states == [1,0,1]:
        #             print(f"initial state: {env.initial_states}")
        #             print(episodes)
        #             print(f"111: {Q['111']}")
        #             print(f"111222111: {Q['111222111']}")
        #             break
        # The policy is improved implicitly by changing the Q dictionary

    return Q, policy

if __name__ == '__main__':
    env = SelfEnv_2round()
    Q, stats = mc_control_epsilon_greedy(env, 10000, epsilon=0.5)
    # plotting.plot_episode_stats(stats)
    # inference(env, Q)
    inference_all(env, Q)