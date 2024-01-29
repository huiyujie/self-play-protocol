import random
import time

import tensorflow as tf
import numpy as np

from tf_agents.environments import tf_py_environment
from tf_agents.specs import tensor_spec
from tf_agents.utils import common
from tf_agents.networks import sequential

from replay_buffer import init_reverb_replay_buffer
from MultiSM import MultiStateMachine
from checkpoint import restore_policy, save_policy
from custom_dqn_agent import DqnAgent
from config import configuration, FC_LAYER_PARAMS
from atomic_commit.AtomicCommitSMEnv import AtomicCommitSMEnv
from distributed_locking.DistributedLockingEnv import DistributedLockingEnv
from import_functions import import_driver, import_verifier
from utils import print_digit_information, log, parse_arg

# num_paralle_calls should be smaller than batch_size
batch_size = 64
num_parallel_calls = 16
def init_q_net(env):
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

    emb = tf.keras.layers.Embedding(8, 20, input_length=env.obs_shape)
    mean_emb = tf.keras.layers.Lambda(lambda x: tf.keras.backend.max(x, axis=1))
    # QNetwork consists of a sequence of Dense layers followed by a dense layer
    # with `num_actions` units to generate one q_value per available action as
    # its output.
    dense_layers = [dense_layer(num_units) for num_units in FC_LAYER_PARAMS]
    q_values_layer = tf.keras.layers.Dense(
        num_actions,
        activation=None,
        kernel_initializer=tf.keras.initializers.RandomUniform(
            minval=-0.03, maxval=0.03),
        bias_initializer=tf.keras.initializers.Constant(-0.2))
    q_net = sequential.Sequential(dense_layers + [q_values_layer])
    return q_net

def init_agent(py_env, tf_env, iteration, collect_iter):
    this_func = "init_agent"
    # q_net = q_network.QNetwork(input_tensor_spec=tf_env.observation_spec(),
    #                            action_spec=tf_env.action_spec(),
    #                            fc_layer_params=(64, 32))
    q_net = init_q_net(py_env)

    train_step_counter = tf.Variable(0)
    lr = tf.compat.v1.train.exponential_decay(
        learning_rate=0.01,
        global_step=train_step_counter,
        decay_rate=0.1,
        decay_steps=iteration,
    )

    epsilon = tf.compat.v1.train.polynomial_decay(
        learning_rate=0.5,
        global_step=train_step_counter,
        decay_steps=iteration * (collect_iter - 1),
        end_learning_rate=0.1,
        power=1
    )

    optimizer = tf.keras.optimizers.Adam(learning_rate=lr)
    agent = DqnAgent(
        tf_env.time_step_spec(),
        tf_env.action_spec(),
        q_network=q_net,
        optimizer=optimizer,
        target_update_period=10,
        epsilon_greedy=epsilon,
        td_errors_loss_fn=common.element_wise_squared_loss,
        train_step_counter=train_step_counter)

    agent.initialize()
    log(this_func, f"{agent.collect_data_spec}")
    return agent

def train(num_episodes, iteration, collect_iter, players, protocol, save_dir):
    conf = configuration(players, protocol, collect_iter, num_episodes, iteration)
    # import functions based on protocol
    collect_data = import_driver(protocol)
    verify = import_verifier(protocol)

    conf.log()
    this_func = "TRAIN"
    envs = [None] * players
    tf_envs = [None] * players
    datasets = [None] * players
    multi_sm = MultiStateMachine(players, protocol)
    for i in range(players):
        if protocol == "atomic_commit":
            envs[i] = AtomicCommitSMEnv(players, i, multi_sm, conf)
        elif protocol == "distributed_locking":
            envs[i] = DistributedLockingEnv(players, i, multi_sm, conf)
        tf_envs[i] = tf_py_environment.TFPyEnvironment(envs[i])

    agents = [None] * players
    observers = [None] * players
    buffers = [None] * players

    for i in range(players):
        agents[i] = init_agent(envs[i], tf_envs[i], iteration, collect_iter)
        observers[i], buffers[i] = init_reverb_replay_buffer(agents[i], f"uniform_table_{i}")

    # evl = evaluator(players, agents[0])
    # tracker = Tracker(players, agents[0], evl)
    # check the initial policy
    # evl.evaluate(envs[0], tf_envs[0], agents[0].policy)
    model_idx = 0
    for coll_it in range(collect_iter):
        print(f"COLLECT ITERATION: {coll_it+1}")
        done = False
        random.seed(time.perf_counter())
        collect_data(envs, agents, observers, num_episodes, players)
        for i in range(players):
            datasets[i] = iter(buffers[i].as_dataset(num_parallel_calls=num_parallel_calls,
                                            sample_batch_size=batch_size,
                                            num_steps=1))

        loss = 0.
        s = time.time()
        for it in range(iteration):
            exp, unused_info = next(datasets[0])
            log(this_func, f"exp: {exp}")
            # if conf.is_memory:
            #     targets = tracker.track_all(exp)
            # else:
            #     tracker.track_all(exp)
            #     targets = exp.reward.numpy()
            targets = exp.reward.numpy()
            # tracker.get_action_reward_count(exp)
            train_loss = agents[0].my_train(exp, targets).loss
            loss += train_loss.numpy()

            if (it+1) % int(iteration / 100) == 0:
                e = time.time()
                elapse = e - s
                s = time.time()
                print("##################################################")
                print(f"Current Epsilon: {agents[0].collect_policy._get_epsilon()}")
                print(f"COLLECT ITER: {coll_it+1}, ITER {it+1}: avg_loss: {np.round(loss / 100, 5)}")
                print(f"Profile: elapse {elapse} seconds for training")
                # tracker.get_all_states()
                # tracker.clear_all()
                loss = 0.
                print("###################")
                print(f"EVALUATING")
                # pass_all = evl.evaluate(envs[0], tf_envs[0], agents[0].policy)
                # save_policy(f"{save_dir}_{model_idx}", agents[0].policy)
                s_v = time.time()
                pass_all = verify(agents[0].policy, players, protocol, False)
                e_v = time.time()
                print(f"Profile: elapse {e_v - s_v} seconds for verifying")
                model_idx += 1
                # failed_case = evaluate(envs, tf_envs, [a.policy for a in agents], 1000, players)
                if pass_all:
                    save_policy(f"{save_dir}_{model_idx}", agents[0].policy)
                    print(f"PASS ALL")
                    done = True
                    break

        if done:
            break

    print("EVAL")
    # evaluate(envs, tf_envs, [a.policy for a in agents], 1000, players, True)

    return agents[0]



if __name__ == "__main__":
    print_digit_information()
    opt = parse_arg()
    print(opt)
    # num_episodes: number of episodes for data collection
    # iteration: training iteration in each collect_iter
    # collect_iter: iterations to collect new data
    agent = train(num_episodes=opt.num_episodes,
                  iteration=opt.iteration,
                  collect_iter=opt.collect_iter,
                  players=opt.players,
                  protocol=opt.protocol,
                  save_dir=opt.save_dir)

    if opt.save_dir:
        print(f"SAVE policy to {opt.save_dir}")
        save_policy(opt.save_dir, agent.policy)

    if opt.load_dir:
        print(f"LOAD policy from {opt.load_dir}")
        policy = restore_policy(opt.load_dir)
    else:
        policy = agent.policy





