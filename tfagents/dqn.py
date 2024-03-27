import queue
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import tensorflow as tf
import numpy as np

from tf_agents.environments import tf_py_environment
from tf_agents.specs import tensor_spec
from tf_agents.utils import common
from tf_agents.networks import sequential

from replay_buffer import init_reverb_replay_buffer
from MultiSM import MultiStateMachine
from checkpoint import restore_policy, save_policy, save_checkpointer, load_checkpointer
from custom_dqn_agent import DqnAgent
from config import configuration, FC_LAYER_PARAMS, EPSILON, LEARNING_RATE, LOSS_FN, REFINE_THRESH
from atomic_commit.AtomicCommitSMEnv import AtomicCommitSMEnv
from distributed_locking.DistributedLockingEnv import DistributedLockingEnv
from import_functions import import_driver, import_verifier
from inference import evaluator
from simple_counter.CounterEnv import CounterEnv
from simple_counter.ComplexCounterEnv import ComplexCounterEnv
from math_func.MathEnv import MathEnv
from tfagents.informal_verifier import informal_verifier
from transformer_network import init_transformer_network
from track import Tracker
from utils import print_digit_information, log, parse_arg

# num_paralle_calls should be smaller than batch_size
batch_size = 60
num_parallel_calls = 16 if batch_size >= 16 else 1

queue_lock = threading.Lock()
model_queue = queue.Queue(10)
terminate_event = threading.Event()
# Set CPU as available physical device
# tf.config.set_visible_devices([], 'GPU')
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

def init_agent(py_env, tf_env, q_net, iteration, collect_iter):
    this_func = "init_agent"
    # q_net = q_network.QNetwork(input_tensor_spec=tf_env.observation_spec(),
    #                            action_spec=tf_env.action_spec(),
    #                            fc_layer_params=(64, 32))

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

    optimizer = tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE)
    if LOSS_FN == "element_wise_squared_loss":
        loss_fn = common.element_wise_squared_loss
    elif LOSS_FN == "element_wise_huber_loss":
        loss_fn = common.element_wise_huber_loss
    agent = DqnAgent(
        tf_env.time_step_spec(),
        tf_env.action_spec(),
        q_network=q_net,
        optimizer=optimizer,
        target_update_period=10,
        epsilon_greedy=EPSILON,
        td_errors_loss_fn=loss_fn,
        train_step_counter=train_step_counter)

    agent.initialize()
    log(this_func, f"{agent.collect_data_spec}")
    return agent

def consumer(verify, players, protocol, conf, save_dir):
    envs = [None] * players
    tf_envs = [None] * players
    multi_sm = MultiStateMachine(players, protocol)
    for i in range(players):
        if protocol == "atomic_commit":
            envs[i] = AtomicCommitSMEnv(players, i, multi_sm, conf)
        elif protocol == "distributed_locking":
            envs[i] = DistributedLockingEnv(players, i, multi_sm, conf)
        tf_envs[i] = tf_py_environment.TFPyEnvironment(envs[i])
    while True:
        if terminate_event.is_set():
            break
        try:
            (iter, policy) = model_queue.get(timeout=5)
            print(f"Consume model: {iter}")
            s_v = time.time()
            pass_all = verify(policy, envs, tf_envs, players, protocol, False)
            e_v = time.time()
            # print(f"Profile: elapse {e_v - s_v} seconds for verifying")
            model_queue.task_done()
            if pass_all:
                save_policy(f"{save_dir}_policy_{iter}", policy)
                print("PASS ALL")
                terminate_event.set()
                break
        except queue.Empty:
            pass

def train(opt, num_episodes, iteration, collect_iter, players, protocol, save_dir, load_dir=None):
    conf = configuration(opt)
    # import functions based on protocol
    collect_data = import_driver(protocol)
    verify = import_verifier(protocol)

    conf.log(opt)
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
        elif protocol == "counter":
            envs[i] = ComplexCounterEnv(players, i, multi_sm, conf)
        elif protocol == "math":
            envs[i] = MathEnv(players, i, multi_sm, conf)
        tf_envs[i] = tf_py_environment.TFPyEnvironment(envs[i])
    all_combs = range(2**players) #TODO: this should be case-wise
    agents = [None] * players
    observers = [None] * players
    buffers = [None] * players

    q_net = init_q_net(envs[0]) if opt.model == "mlp" else init_transformer_network(envs[0])
    for i in range(players):
        agents[i] = init_agent(envs[i], tf_envs[i], q_net, iteration, collect_iter)

    observers[0], buffers[0] = init_reverb_replay_buffer(agents[0], f"uniform_table_{0}")

    # Load saved checkpointer from <load_dir> to agents[0]
    if load_dir:
        load_checkpointer(load_dir, agents[0])
    # create another checkpointer incase we want to save model to another directory
    train_checkpointer = save_checkpointer(save_dir, agents[0])

    # workers = 4
    # pool = ThreadPoolExecutor(max_workers=workers)
    # futures = []
    # for i in range(workers):
    #     f = pool.submit(consumer, verify, players, protocol, conf, save_dir)
    #     futures.append(f)

    failed_cases = None
    failed_thresh = 2**players
    for coll_it in range(collect_iter):
        if coll_it % 500 == 0:
            print(f"COLLECTING DATA {coll_it}")

        random.seed(time.perf_counter())
        collect_data(envs, agents, observers, 20, players,
                     coll_it >= REFINE_THRESH, failed_cases)
        datasets[0] = iter(buffers[0].as_dataset(num_parallel_calls=num_parallel_calls,
                                            sample_batch_size=batch_size,
                                            num_steps=1))
        s = time.time()
        for _ in range(3):
            exp, unused_info = next(datasets[0])
            log(this_func, f"exp: {exp}")
            # tracker.track_all(exp)
            targets = exp.reward.numpy()
            train_loss = agents[0].my_train(exp, targets).loss
        e = time.time()
        # print(f"Profile: elapse {e - s} seconds for training")
        if coll_it % 2 == 0:
            s_v = time.time()
            # failed_case can be NONE if coll_it is smaller than REFINE_THRESH
            pass_failed_case, failed_cases = informal_verifier(agents[0].policy, conf,
                                                    envs, tf_envs,
                                                    failed_cases,
                                                    players, protocol,
                                                    coll_it >= REFINE_THRESH, failed_thresh, False)
            if pass_failed_case:
                pass_all, failed_cases = informal_verifier(agents[0].policy, conf,
                                                envs, tf_envs,
                                                all_combs,
                                                players, protocol,
                                                coll_it >= REFINE_THRESH, failed_thresh, False)
                if pass_all:
                    save_policy(f"{save_dir}_policy_{coll_it}", agents[0].policy)
                    train_checkpointer.save(agents[0].train_step_counter)
                    print("PASS ALL")
                    terminate_event.set()
                    break
            e_v = time.time()
            # print(f"Profile: elapse {e_v - s_v} seconds for verifying")

        if terminate_event.is_set():
            break
        buffers[0].clear()

    print("singal the terminate event")
    terminate_event.set()
    print("join the model queue")
    model_queue.join()
    print("Shutdown the pool")
    # pool.shutdown(wait=False)
    # tracker.get_all_states()
    return agents[0]



if __name__ == "__main__":
    print_digit_information()
    opt = parse_arg()
    print(opt)
    # num_episodes: number of episodes for data collection
    # iteration: training iteration in each collect_iter
    # collect_iter: iterations to collect new data
    agent = train(opt,
                  num_episodes=opt.num_episodes,
                  iteration=opt.iteration,
                  collect_iter=opt.collect_iter,
                  players=opt.players,
                  protocol=opt.protocol,
                  save_dir=opt.save_dir,
                  load_dir=opt.load_dir)

    if opt.save_dir:
        save_policy(f"{opt.save_dir}_policy", agent.policy)





