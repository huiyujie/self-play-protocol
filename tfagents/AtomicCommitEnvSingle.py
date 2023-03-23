import copy
import random
import time

import tensorflow as tf
import numpy as np

from tf_agents.environments import py_environment
from tf_agents.environments import tf_environment
from tf_agents.environments import tf_py_environment
from tf_agents.environments import utils
from tf_agents.specs import array_spec
from tf_agents.specs import tensor_spec
from tf_agents.trajectories import time_step as ts

from utils import construct_bits_string, pad_input_state, map_idx_to_action, log
from reward import Stat, validate, Act


class AtomicCommitEnvSingle(py_environment.PyEnvironment):
    def __init__(self, players, index):
        self.players = players
        self.obs_shape = (players + 1) * players
        self._action_spec = array_spec.BoundedArraySpec(shape=(), dtype=np.int32, minimum=0, maximum=2, name="action")
        self._observation_spec = array_spec.BoundedArraySpec(shape=(self.obs_shape, ), dtype=np.int32,
                                                             minimum=0, maximum=6, name="observation")
        self._reward_spec = array_spec.ArraySpec(shape=(), dtype=np.float32, name="reward")
        self.initial_states = [0] * self.players
        self.initial_state = 0
        self.current_round = 1
        self.prev_action = [0] * players
        self.cur_action = [0]*players
        self.cur_action_idx = [0] * players
        self.final_decision = [None] * players
        self.crash_nodes = set()
        self.states = None
        self._done = False
        self.index = index

    def action_spec(self):
        return self._action_spec

    def observation_spec(self):
        return self._observation_spec

    def reward_spec(self):
        return self._reward_spec

    def my_reset(self):
        self.crash_nodes = set()
        self.current_round = 1
        self.prev_action = [0] * self.players
        self.cur_action = [0] * self.players
        self.cur_action_idx = [0] * self.players
        self.final_decision = [None] * self.players
        self.initial_states = [0] * self.players
        self.initial_state = 10
        self.states = None
        self._done = False

    def set_initial_states(self, s):
        self.initial_states = s

    def set_states(self, states):
        self._states = states

    def _reset(self):
        return ts.restart(np.array(pad_input_state(self.states, self.players, self.index), dtype=np.int32),
                          reward_spec=self._reward_spec)

    def _step(self, action):
        this_func = "step"
        log(this_func, f"{self.states}")
        rewards = validate(self, self.cur_action)
        self.current_round += 1

        if self._done:
            return ts.termination(np.array(self.states, dtype=np.int32), np.array(rewards[self.index], dtype=np.float32),
                                     outer_dims=())
        else:
            return ts.transition(np.array(self.states, dtype=np.int32), np.array(rewards[self.index], dtype=np.float32),
                                    discount=1.0, outer_dims=())

    def set_action(self, action):
        if tf.is_tensor(action):
            action = action.numpy()
        self.cur_action = action

# env = AtomicCommitEnv(3)
# # utils.validate_py_environment(env, episodes=5)
# tf_env = tf_py_environment.TFPyEnvironment(env)
# print(tf_env.action_spec())
# time_step = tf_env.reset()
# print(time_step)
# while not time_step.is_last():
#     time_step = tf_env.step(tf.constant([[4, 4, 4]]))
#     print(time_step)

