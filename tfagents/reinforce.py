import copy
import random
import time

import tensorflow as tf
import numpy as np

from tf_agents.environments import tf_py_environment
from tf_agents.agents.dqn import dqn_agent
from tf_agents.specs import tensor_spec
from tf_agents.utils import common
from tf_agents.networks import sequential

from tf_agents.agents.reinforce import reinforce_agent
from tf_agents.networks import actor_distribution_network
from AtomicCommitEnvSingle import AtomicCommitEnvSingle
from replay_buffer import init_reverb_replay_buffer, init_reverb_episode_buffer
from AtomicCommitSM_driver import collect_data, evaluate
from eval import compute_avg_reward
from AtomicCommitSMEnv import AtomicCommitSMEnv
from MultiSM import MultiStateMachine
from checkpoint import restore_policy, save_policy
from my_network import my_network
from utils import print_digit_information, log, parse_arg


def init_agent(py_env, tf_env):
    this_func = "init_agent"

    actor_net = actor_distribution_network.ActorDistributionNetwork(
        tf_env.observation_spec(),
        tf_env.action_spec(),
        fc_layer_params=(64, 32,))

    # actor_net = my_network(
    #     py_env,
    #     tf_env.observation_spec(),
    #     tf_env.action_spec(),
    #     fc_layer_params=(64, 32,))
    train_step_counter = tf.Variable(0)

    optimizer = tf.keras.optimizers.Adam(learning_rate=1e3)
    agent = reinforce_agent.ReinforceAgent(
        tf_env.time_step_spec(),
        tf_env.action_spec(),
        actor_network=actor_net,
        optimizer=optimizer,
        normalize_returns=True,
        train_step_counter=train_step_counter)

    agent.initialize()
    log(this_func, f"{agent.collect_data_spec}")
    return agent

def train(num_episodes, iteration, collect_iter, players):
    this_func = "TRAIN"
    envs = [None] * players
    tf_envs = [None] * players
    datasets = [None] * players
    multi_sm = MultiStateMachine(players)
    for i in range(players):
        envs[i] = AtomicCommitSMEnv(players, i, multi_sm)
        tf_envs[i] = tf_py_environment.TFPyEnvironment(envs[i])

    # agents = [None] * players
    # observers = [None] * players
    # buffers = [None] * players
    # for i in range(players):
    #     agents[i] = init_agent(envs[i], tf_envs[i])
    #     observer, buffer = init_reverb_replay_buffer(agents[i], f"uniform_table_{i}")
    #     observers[i] = observer
    #     buffers[i] = buffer
    agent = init_agent(envs[0], tf_envs[0])
    observer, buffer = init_reverb_episode_buffer(agent, f"uniform_table")


    for it in range(collect_iter):
        print(f"collect iteration: {it}")
        driver_time = 0
        read_time = 0
        train_time = 0

        collect_data(envs, tf_envs, [agent], [observer], num_episodes, players)
        agent.train_step_counter.assign(0)
        dataset = iter(buffer.as_dataset(sample_batch_size=1))
        loss = 0.
        for i in range(iteration):
            exp, _ = next(dataset)
            train_loss = agent.train(experience=exp).loss
            loss += train_loss.numpy()

            if i % 100 == 0:
                print(f"iter {i}: avg_loss: {np.round(loss / 100, 5)}")
                loss = 0.

        buffer.clear()



    print("EVAL")
    if opt.load_dir:
        print(f"LOAD policy from {opt.load_dir}")
        policy = restore_policy(opt.load_dir)
    else:
        policy = agent.policy
    evaluate(envs, tf_envs, [agent.policy], 500, players)

    return agent



if __name__ == "__main__":
    print_digit_information()
    opt = parse_arg()
    print(opt)
    # num_episodes: number of episodes for data collection
    # iteration: training iteration in each train_iter
    # collect_iter: iterations to collect new data
    agent = train(num_episodes=800, iteration=1000, collect_iter=5, players=opt.players)

    if opt.save_dir:
        print(f"SAVE policy to {opt.save_dir}")
        save_policy(opt.save_dir, agent.policy)

    # if opt.load_dir:
    #     print(f"LOAD policy from {opt.load_dir}")
    #     policy = restore_policy(opt.load_dir)
    # else:
    #     policy = agent.policy


