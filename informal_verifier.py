import multiprocessing
import time
from tf_agents.environments import tf_py_environment
from tf_agents.trajectories import policy_step
from model import AlphaNet
from action_freezer import ActionFreezer
from distributed_locking.DistributedLockingEnv import DistributedLockingEnv
from distributed_locking import DistributedLocking
from math_func.MathEnv import MathEnv
from math_func import Math
from primary_backup.PrimaryBackupEnv import PrimaryBackupEnv
from primary_backup import PrimaryBackup
from generate_combs import generate_all_combs
from MultiSM import MultiStateMachine
from checkpoint import load_checkpointer
from config import configuration
from init_agent import init_agent
from init_network import init_q_net
from utils import hash_observation, log, parse_arg, divide_list
from atomic_commit.AtomicCommitSMEnv import AtomicCommitSMEnv
from atomic_commit import AtomicCommitSM
from atomic_commit import State as AtomicComitState
import primary_backup.State as PBState
from typing import Dict

import numpy as np
from multiprocessing import Pool
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"  # INFO and WARNING messages are not printed
import tensorflow as tf

tf.get_logger().setLevel("ERROR")


class_map = {
    "math": (MathEnv, Math),
    "distributed_locking": (DistributedLockingEnv, DistributedLocking),
    "primary_backup": (PrimaryBackupEnv, PrimaryBackup),
    "atomic_commit": (AtomicCommitSMEnv, AtomicCommitSM),
}

os.environ["TF_NUM_INTRAOP_THREADS"] = "1"
os.environ["TF_NUM_INTEROP_THREADS"] = "1"


# Get gt action for primary backup at this point. TODO: Add more protocols
def gt_action(obs, round):
    # obs = obs[1:]
    if round == 1:
        # Consists of LocalOne, LocalZero, and crash
        if PBState.State.LocalOne.value in obs and PBState.State.LocalZero.value in obs:
            return int(PBState.State.One.value)
        # Consists of LocalZero and crash
        elif PBState.State.LocalOne.value in obs:
            return int(PBState.State.DoNothing_One.value)
        elif PBState.State.LocalZero.value in obs:
            return int(PBState.State.DoNothing_Zero.value)
    if round == 2:
        if PBState.State.One.value in obs:
            return int(PBState.State.One.value)
        elif PBState.State.Zero.value in obs:
            return int(PBState.State.Zero.value)
        elif PBState.State.DoNothing_One.value in obs:
            return int(PBState.State.One.value)
        else:
            return int(PBState.State.Zero.value)
    else:
        if PBState.State.DoNothing_One.value in obs or PBState.State.One.value in obs:
            return int(PBState.State.One.value)
        elif (
            PBState.State.DoNothing_Zero.value in obs or PBState.State.Zero.value in obs
        ):
            return int(PBState.State.Zero.value)
        else:
            return int(PBState.State.DoNothing_One.value)


def custom_action(time_step, q_net, protocol, mapping, round, verbose=False):
    # Note: Force all commit cases to commit for atomic commit protocol
    if protocol == "atomic_commit" and np.all(
        time_step.observation == int(AtomicComitState.State.LocalCommit.value)
    ):
        return int(AtomicComitState.State.Commit.value) - 1
    # if round == 1 and protocol == "primary_backup" and set(time_step.observation) <= {int(PrimaryBackup.State.LocalOne.value)}:
    #     return int(PrimaryBackup.State.DoNothing_One.value)
    # elif round == 1 and protocol == "primary_backup" and int(PrimaryBackup.State.LocalZero.value) in time_step.observation:
    #     return int(PrimaryBackup.State.DoNothing_Zero.value)

    obs = tf.expand_dims(time_step.observation, 0)
    logits = q_net(obs, step_type=time_step.step_type, training=False)
    numpy_array = logits[0].numpy()
    # Find the index with the largest value in the NumPy array
    index = np.argmax(numpy_array)
    if verbose:
        update_map(time_step.observation.tolist(), index, logits, mapping, round)
    return index

def softmax(x):
    # Subtract the max value for numerical stability
    e_x = np.exp(x - np.max(x))
    return e_x / e_x.sum(axis=0)

def mcts_custom_action(time_step, model, action_space, mapping, round, verbose=False):
    obs = tf.expand_dims(time_step.observation, 0)
    # Compute value network
    values = []
    for a in range(action_space):
        value_states = np.append(obs, [[a]], axis=1)
        q_value = model.value_model(value_states)
        values.append(np.squeeze(q_value.numpy()).tolist())

    # Compute policy network
    policies = softmax(np.squeeze(model.policy_model(obs).numpy())).tolist()
    cutoff_idx = 2
    if round == 1:
        index = np.argmax(np.array(values[cutoff_idx:])) + cutoff_idx
    else:
        index = np.argmax(np.array(values))
    if verbose:
        update_map(time_step.observation.tolist(), index, values, policies, mapping, round)
    return index

def update_map(state, action, logits, policies, mapping, round):
    obs_list = hash_observation(state)
    if obs_list not in mapping[round]:
        mapping[round][obs_list] = (logits, policies, action)


def get_action(state, cache: Dict[str, int]):
    hashed_state = hash_observation(state)
    if hashed_state in cache:
        return cache[hashed_state]
    return None


def cache_action(state, cache: Dict[str, int], action: int):
    hashed_state = hash_observation(state)
    if hashed_state in cache:
        assert cache[hashed_state] == action
    else:
        cache[hashed_state] = action
    return action


def launch_verify(
    p_id,
    q_network,
    freezer,
    all_combs,
    combs_key,
    players,
    num_round,
    protocol,
    shared_action_cache,
    is_testall=True,
    is_log=False,
    verbose=False,
    is_gt=False,
):
    # is_log: used to print out transition lists
    ###
    # verbose: track the observation-action mapping and the q values of each action
    # (TODO: probablly can combine with is_log flag in the future)
    ###
    # is_gt: ground truth flag, if True, the model will always return the human defined action (no nerual network involved)

    state_action = {}
    for i in range(num_round):
        state_action[i + 1] = {}
    action_cache = {}

    this_func = f"Launch_verify: process id: {p_id}"
    ProtocolEnv = class_map.get(protocol)[0]
    Protocol = class_map.get(protocol)[1]
    envs = [None] * players
    multi_sm = MultiStateMachine(players, protocol)
    for i in range(players):
        envs[i] = ProtocolEnv(players, i, num_round, multi_sm, is_training=False)

    if protocol == "primary_backup":
        curr_model = AlphaNet(players * 2 + 1, 4)
    elif protocol == "distributed_locking":
        curr_model = AlphaNet(players + 1, 2)
    curr_model.load(q_network)

    failed_cnt = 0
    failed = []
    # traverse all possible input space
    for key in combs_key:
        input_setting = all_combs[key]
        log(this_func, 2, f"input: {input_setting}")
        Protocol.reset_envs(envs, players, input=input_setting)
        time_steps = [None] * players
        next_time_steps = [None] * players
        for p_idx in range(players):
            time_steps[p_idx] = envs[p_idx].reset()
        while not time_steps[0].is_last():
            for ts in time_steps:
                log(this_func, 2, f"{ts.observation}")
            action_steps = []
            actions = []
            for p_idx in range(players):
                action = get_action(time_steps[p_idx].observation, action_cache)

                # if the node crashed
                if p_idx in envs[0].crash_nodes:
                    actions.append(int(PBState.State.Lost.value))
                    action_step = policy_step.PolicyStep(
                        action=int(PBState.State.Lost.value)
                    )
                    action_steps.append(action_step)
                    continue

                if action is None:
                    if is_gt:
                        action = gt_action(
                            time_steps[p_idx].observation, envs[p_idx].current_round
                        )
                        update_map(
                            time_steps[p_idx].observation,
                            action,
                            None,
                            state_action,
                            envs[p_idx].current_round,
                        )
                    else:
                        if freezer.is_freezed():
                            action = freezer.apply_freeze_rules(
                                time_steps[p_idx].observation.tolist(), players
                            )
                        if action is None:
                            action = mcts_custom_action(
                                time_steps[p_idx],
                                curr_model,
                                envs[p_idx].action_space,
                                state_action,
                                envs[p_idx].current_round,
                                verbose,
                            )
                    cache_action(time_steps[p_idx].observation, action_cache, action)
                action_step = policy_step.PolicyStep(action=action)
                action_steps.append(action_step)
                actions.append(action)
                # print(f"{list(map(lambda x : meaning_mapping[int(x[1])] if x[0] != 0 else x[1], enumerate(
                # time_steps[p_idx].observation.numpy().squeeze())))} -> " f"{meaning_mapping[int(
                # action_step.action)]}")
            log(this_func, 2, f"action selected: {actions}")
            Protocol.step_envs(envs, actions, players, input=input_setting)
            for p_idx in range(players):
                next_time_steps[p_idx] = envs[p_idx].step(action_steps[p_idx])

            time_steps = next_time_steps[:]

        # check final time_steps to check if the model is correct
        for ts in time_steps:
            if ts.reward < 0:
                if not is_testall:
                    return [key]
                else:
                    failed_cnt += 1
                    failed.append(key)
                    break

        # if is_testall and failed_cnt == failed_thresh:
        #     break

    if is_testall:
        assert failed_cnt == len(failed)

    if verbose:
        for round in state_action:
            print(f"Round {round} Observation-Action Mapping:")
            for obs in state_action[round]:
                print(f"{obs}: {state_action[round][obs]}")

    if is_log:
        for obs in action_cache:
            if obs not in shared_action_cache:
                shared_action_cache[obs] = action_cache[obs]

    return failed


class Verifier:
    def __init__(self, num_process, all_combs, freezer):
        self.num_process = num_process
        self.pool = Pool(num_process)
        self.all_combs = all_combs
        self.freezer = freezer

    def finish(self):
        self.pool.close()
        self.pool.join()


def sequential_verify(
    opt,
    q_network,
    verifier,
    all_combs,
    combs_id,
    num_process,
    is_testall,
    is_log,
    is_verbose,
):
    this_func = "sequential_verify"
    failed = launch_verify(
        0,
        q_network,
        verifier.freezer,
        all_combs,
        combs_id,
        opt.players,
        opt.rounds,
        opt.protocol,
        is_testall,
        is_log,
        is_verbose,
    )
    return len(failed) == 0, failed


def parallel_verify(
    opt,
    q_network,
    verifier,
    all_combs,
    combs_id,
    num_process,
    is_testall,
    is_log,
    is_verbose,
    is_gt=False,
):
    this_func = "parallel_verify"
    failed = []
    divided_id = divide_list(combs_id, num_process)

    manager = multiprocessing.Manager()
    shared_action_cache = manager.dict()

    results = [
        verifier.pool.apply_async(
            launch_verify,
            (
                i,
                q_network,
                verifier.freezer,
                all_combs,
                divided_id[i],
                opt.players,
                opt.rounds,
                opt.protocol,
                shared_action_cache,
                is_testall,
                is_log,
                is_verbose,
                is_gt,
            ),
        )
        for i in range(num_process)
    ]
    for r in results:
        failed.extend(r.get())

    if is_log:
        for obs in shared_action_cache:
            formatted_obs = obs.replace("[", "").replace("]", "").replace(" ", ",")
            print(f"{formatted_obs}:{shared_action_cache[obs]}")

    return len(failed) == 0, failed


def informal_verify(
    opt,
    q_network,
    verifier,
    all_combs,
    combs_id,
    num_process,
    is_testall,
    is_log,
    is_verbose=False,
    is_gt=False,
):
    return parallel_verify(
        opt,
        q_network,
        verifier,
        all_combs,
        combs_id,
        num_process,
        is_testall,
        is_log,
        is_verbose,
        is_gt,
    )


if __name__ == "__main__":
    opt = parse_arg()
    print(opt)
    if not opt.gpu:
        # Set CPU as available physical device
        tf.config.set_visible_devices([], "GPU")
    else:
        # Don't allocate all gpu memory for one process
        gpus = tf.config.experimental.list_physical_devices("GPU")
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    conf = configuration(opt)

    all_combs = generate_all_combs(opt.players, opt.rounds)
    id_input_map = {i: comb for i, comb in enumerate(all_combs)}
    if opt.test_id is not None:
        test_list = [opt.test_id]
        num_process = 1
    else:
        test_list = list(id_input_map.keys())
        num_process = 8

    freezer = ActionFreezer(opt.protocol, enable_freeze=opt.freeze)
    v = Verifier(num_process, all_combs, freezer)

    ProtocolEnv = class_map.get(opt.protocol)[0]
    Protocol = class_map.get(opt.protocol)[1]
    envs = [None] * opt.players
    tf_envs = [None] * opt.players
    multi_sm = MultiStateMachine(opt.players, opt.protocol)
    for i in range(opt.players):
        envs[i] = ProtocolEnv(opt.players, i, opt.rounds, multi_sm, is_training=False)
        tf_envs[i] = tf_py_environment.TFPyEnvironment(envs[i])

    q_net = init_q_net(envs[0])
    agent = init_agent(tf_envs[0], q_net)
    load_checkpointer(opt.load_dir, agent)

    s = time.time()
    res, failed_cases = informal_verify(
        opt,
        opt.load_dir,
        v,
        all_combs,
        test_list,
        v.num_process,
        is_testall=True,
        is_log=False,
        is_verbose=opt.verbose,
    )
    e = time.time()

    print(f"elapsed time: {e - s} seconds")
    print(f"Number of failed cases: {len(failed_cases)} ({len(all_combs)} in total)")
    v.finish()
