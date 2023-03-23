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

from AtomicCommitEnvSingle import AtomicCommitEnvSingle
from replay_buffer import init_reverb_replay_buffer
from driver import collect_data
from eval import compute_avg_reward
from utils import print_digit_information, log


def init_q_net(env):
    fc_layer_params = (64,)
    action_tensor_spec = tensor_spec.from_spec(env.action_spec())
    num_actions = action_tensor_spec.maximum - action_tensor_spec.minimum + 1

    # Define a helper function to create Dense layers configured with the right
    # activation and kernel initializer.
    def dense_layer(num_units):
        return tf.keras.layers.Dense(
            num_units,
            activation=tf.keras.activations.relu,
            kernel_initializer=tf.keras.initializers.VarianceScaling(
                scale=2.0, mode='fan_in', distribution='truncated_normal'))

    emb = tf.keras.layers.Embedding(7, 20, input_length=env.obs_shape)
    mean_emb = tf.keras.layers.Lambda(lambda x: tf.keras.backend.mean(x, axis=1))
    # QNetwork consists of a sequence of Dense layers followed by a dense layer
    # with `num_actions` units to generate one q_value per available action as
    # its output.
    dense_layers = [dense_layer(num_units) for num_units in fc_layer_params]
    q_values_layer = tf.keras.layers.Dense(
        num_actions,
        activation=None,
        kernel_initializer=tf.keras.initializers.RandomUniform(
            minval=-0.03, maxval=0.03),
        bias_initializer=tf.keras.initializers.Constant(-0.2))
    q_net = sequential.Sequential([emb] + [mean_emb] + dense_layers + [q_values_layer])
    return q_net

def init_agent(py_env, tf_env):
    this_func = "init_agent"
    # q_net = q_network.QNetwork(input_tensor_spec=tf_env.observation_spec(),
    #                            action_spec=tf_env.action_spec(),
    #                            fc_layer_params=(64, 32))
    q_net = init_q_net(py_env)

    optimizer = tf.keras.optimizers.Adam(learning_rate=0.01)
    agent = dqn_agent.DqnAgent(
        tf_env.time_step_spec(),
        tf_env.action_spec(),
        q_network=q_net,
        optimizer=optimizer,
        target_update_period=20,
        epsilon_greedy=0.3,
        td_errors_loss_fn=common.element_wise_squared_loss)

    agent.initialize()
    log(this_func, f"{agent.collect_data_spec}")
    return agent

def train(num_episodes, iteration, collect_iter, players):
    this_func = "TRAIN"
    envs = [None] * players
    tf_envs = [None] * players
    datasets = [None] * players
    for i in range(players):
        envs[i] = AtomicCommitEnvSingle(players, i)
        tf_envs[i] = tf_py_environment.TFPyEnvironment(envs[i])

    agents = [None] * players
    observers = [None] * players
    buffers = [None] * players
    for i in range(players):
        agents[i] = init_agent(envs[i], tf_envs[i])
        observer, buffer = init_reverb_replay_buffer(agents[i], f"uniform_table_{i}")
        observers[i] = observer
        buffers[i] = buffer

    for i in range(collect_iter):
        driver_time = 0
        read_time = 0
        train_time = 0

        # start = time.perf_counter()
        collect_data(envs, tf_envs, agents, observers, num_episodes, players)
        for p in range(players):
            datasets[p] = iter(buffers[p].as_dataset(num_parallel_calls=16,
                                                sample_batch_size=64,
                                                num_steps=2))
        # end = time.perf_counter()
        # driver_time += (end - start)

        loss = 0.
        for it in range(iteration):
            # start = time.perf_counter()
            exp, unused_info = next(datasets[0])
            # end = time.perf_counter()
            # read_time += (end - start)
            log(this_func, f"exp: {exp}")

            # start = time.perf_counter()
            train_loss = agents[0].train(exp).loss
            # end = time.perf_counter()
            # train_time += (end - start)
            loss += train_loss.numpy()
            if it % 100 == 0:
                print(f"iter {it}: avg_loss: {np.round(loss / 100, 5)}")
                loss = 0.

        print(f"collect: {driver_time}, fetch data: {read_time}, train: {train_time}")

    compute_avg_reward(envs, tf_envs, agents, 5000, players)

    return



if __name__ == "__main__":
    print_digit_information()
    # num_episodes: number of episodes for data collection
    # iteration: training iteration in each train_iter
    # collect_iter: iterations to collect new data
    train(num_episodes=2000, iteration=5000, collect_iter=5, players=5)

