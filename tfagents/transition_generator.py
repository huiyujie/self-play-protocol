from tf_agents.environments import tf_py_environment

from checkpoint import restore_policy
from MultiSM import MultiStateMachine
from atomic_commit.AtomicCommitSMEnv import AtomicCommitSMEnv
from config import IS_ENCODED_HISTORY
from atomic_commit.State import State, meanings
from utils import parse_arg
import itertools
from primary_backup.State import State as PBState

import sys

import numpy as np
from multiprocessing import Pool
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"  # INFO and WARNING messages are not printed
import tensorflow as tf

tf.get_logger().setLevel("INFO")
from tf_agents.environments import tf_py_environment
from distributed_locking.DistributedLockingEnv import DistributedLockingEnv
from distributed_locking import DistributedLocking
from math_func.MathEnv import MathEnv
from math_func import Math
from primary_backup.PrimaryBackupEnv import PrimaryBackupEnv
from primary_backup import PrimaryBackup
from MultiSM import MultiStateMachine
from tfagents.checkpoint import load_checkpointer
from tfagents.config import configuration, LEARNING_RATE, LOSS_FN, EPSILON
from tfagents.custom_dqn_agent import DqnAgent
from tfagents.init_agent import init_agent
from tfagents.init_network import init_q_net
from utils import log, parse_arg
from atomic_commit.AtomicCommitSMEnv import AtomicCommitSMEnv
from atomic_commit import AtomicCommitSM
from atomic_commit import State as AtomicComitState

class_map = {
    "math": (MathEnv, Math),
    "distributed_locking": (DistributedLockingEnv, DistributedLocking),
    "primary_backup": (PrimaryBackupEnv, PrimaryBackup),
    "atomic_commit": (AtomicCommitSMEnv, AtomicCommitSM),
}

states_map = {
    "primary_backup": [
        [PBState.LocalZero.value, PBState.LocalOne.value, PBState.Lost.value],
        [
            PBState.Zero.value,
            PBState.One.value,
            PBState.Lost.value,
            PBState.DoNothing_Zero.value,
            PBState.DoNothing_One.value,
        ],
    ]
}


def generate_pb_transition(players, policy, env, tf_env, log=False):
    from primary_backup.State import State as PBState

    r1 = [PBState.LocalZero.value, PBState.LocalOne.value, PBState.Lost.value]
    r2 = [
        PBState.Zero.value,
        PBState.One.value,
        PBState.Lost.value,
        PBState.DoNothing_Zero.value,
        PBState.DoNothing_One.value,
    ]
    round1_comb = list(itertools.product(r1, repeat=players))
    round2_comb = list(itertools.product(r2, repeat=players))
    for comb in round1_comb:
        comb = list(comb)
        env.states = comb
        time_step = tf_env.reset()
        action_step = policy.action(time_step)
        if log:
            print(f"{','.join(map(str, comb))}:{int(action_step.action)}")

    for comb in round2_comb:
        comb = list(comb)
        env.states = comb
        time_step = tf_env.reset()
        action_step = policy.action(time_step)
        if log:
            print(f"{','.join(map(str, comb))}:{int(action_step.action)}")


if __name__ == "__main__":
    opt = parse_arg()

    ProtocolEnv = class_map.get(opt.protocol)[0]
    Protocol = class_map.get(opt.protocol)[1]

    multi_sm = MultiStateMachine(opt.players, opt.protocol)
    env = ProtocolEnv(opt.players, 0, multi_sm, is_training=False)
    tf_env = tf_py_environment.TFPyEnvironment(env)

    q_net = init_q_net(env)
    agent = init_agent(tf_env, q_net)
    load_checkpointer(opt.load_dir, agent, log=False)

    generate_pb_transition(opt.players, agent.policy, env, tf_env, log=True)
