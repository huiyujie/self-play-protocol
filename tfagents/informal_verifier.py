import sys
from multiprocessing import Pool

import tensorflow as tf
import time
from tf_agents.environments import tf_py_environment
from tf_agents.trajectories import policy_step
from distributed_locking.DistributedLockingEnv import DistributedLockingEnv
from distributed_locking import DistributedLocking
from math_func.MathEnv import MathEnv
from math_func import Math
from MultiSM import MultiStateMachine
from tfagents.checkpoint import restore_policy, load_checkpointer
from tfagents.config import configuration, LEARNING_RATE, LOSS_FN, EPSILON
from tfagents.custom_dqn_agent import DqnAgent
from tfagents.init_agent import init_agent
from tfagents.init_network import init_q_net, init_transformer_network
from utils import log, parse_arg, divide_list

class_map = {
    "math": (MathEnv, Math),
    "distributed_locking": (DistributedLockingEnv, DistributedLocking),
}

def launch_verify(p_id, combs, players, protocol, model, load_dir, is_testall=True, is_log=False):
    this_func = f"Launch_verify: process id: {p_id}"
    ProtocolEnv = class_map.get(protocol)[0]
    Protocol = class_map.get(protocol)[1]
    envs = [None] * players
    tf_envs = [None] * players
    multi_sm = MultiStateMachine(players, protocol)
    for i in range(players):
        envs[i] = ProtocolEnv(players, i, multi_sm)
        tf_envs[i] = tf_py_environment.TFPyEnvironment(envs[i])

    q_net = init_q_net(envs[0]) if model == "mlp" else init_transformer_network(envs[0])
    agent = init_agent(tf_envs[0], q_net)
    load_checkpointer(load_dir, agent)
    failed_cnt = 0
    failed_cases = []
    # traverse all possible input space
    if is_log:
        print(f"Verify range: {combs}")
    for i in list(combs):
        Protocol.reset_envs(envs, players, input=i)
        time_steps = [None] * players
        next_time_steps = [None] * players
        for p_idx in range(players):
            time_steps[p_idx] = tf_envs[p_idx].reset()
        if is_log:
            print("----------------")
        while not time_steps[0].is_last():
            log(this_func, f"{time_steps}")
            action_steps = []
            actions = []
            for p_idx in range(players):
                action_step = agent.policy.action(time_steps[p_idx])
                action_steps.append(action_step)
                actions.append(int(action_step.action))
            # ONLY need to print one combination becasue they are all same
            if is_log:
                # print(policy.wrapped_policy._q_network(time_steps[p_idx].observation))
                print(
                    f"{','.join(map(str, time_steps[0].observation.numpy().squeeze()))}:{int(action_step.action)}")
                # print(f"{list(map(lambda x : meaning_mapping[int(x[1])] if x[0] != 0 else x[1], enumerate(time_steps[p_idx].observation.numpy().squeeze())))} -> "
                #       f"{meaning_mapping[int(action_step.action)]}")
            log(this_func, f"action selected: {actions}")
            Protocol.step_envs(envs, actions, players)
            for p_idx in range(players):
                next_time_steps[p_idx] = tf_envs[p_idx].step(action_steps[p_idx])

            time_steps = next_time_steps[:]

        # check final time_steps to check if the model is correct
        for ts in time_steps:
            if ts.reward < 0:
                if not is_testall:
                    return [i]
                else:
                    ret = False
                    failed_cnt += 1
                    failed_cases.append(i)
                    break

        # if is_testall and failed_cnt == failed_thresh:
        #     break

    if is_testall:
        assert (failed_cnt == len(failed_cases))
    return failed_cases

class Verifier():
    def __init__(self, num_process):
        self.num_process = num_process
        self.pool = Pool(num_process)

    def finish(self):
        self.pool.close()
        self.pool.join()

def informal_verify(opt, load_dir, verifier, combs, is_testall, is_log):
    this_func = "informal_verify"
    failed_cases = []
    divide_combs = divide_list(combs, verifier.num_process)
    results = [verifier.pool.apply_async(launch_verify, (i, divide_combs[i],
                                             opt.players,
                                             opt.protocol,
                                             opt.model,
                                             load_dir,
                                             is_testall,
                                             is_log))
               for i in range(verifier.num_process)]
    for r in results:
        failed_cases.extend(r.get())

    return len(failed_cases) == 0, failed_cases

if __name__ == "__main__":
    opt = parse_arg()
    print(opt)
    if not opt.gpu:
        # Set CPU as available physical device
        tf.config.set_visible_devices([], 'GPU')
    else:
        # Don't allocate all gpu memory for one process
        gpus = tf.config.experimental.list_physical_devices('GPU')
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    conf = configuration(opt)
    v = Verifier(8)
    s = time.time()
    res, failed_cases = informal_verify(opt, opt.load_dir, v, range(2**opt.players),
                                        True, False)
    e = time.time()
    v.finish()
    print(f"elapsed time: {e - s} seconds")
    print(res)
    print(failed_cases)
    print(len(failed_cases))
