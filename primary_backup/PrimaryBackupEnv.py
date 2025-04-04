import numpy as np
from tf_agents.environments import py_environment
from tf_agents.specs import array_spec
from tf_agents.trajectories import time_step as ts

from config import REWARDS
from primary_backup.State import State
from utils import log


class PrimaryBackupEnv(py_environment.PyEnvironment):
    def __init__(self, players, index, num_round, multi_sm, is_history, is_training=True):
        self.idx = index
        self.is_crash = False
        self.players = players
        self.obs_shape = players * 2
        self.action_space = 4
        # Action: 0, and 1 is decision,  2: do nothing
        self._action_spec = array_spec.BoundedArraySpec(
            shape=(), dtype=np.int32, minimum=0, maximum=3, name="action"
        )
        self._observation_spec = array_spec.BoundedArraySpec(
            shape=(self.obs_shape,),
            dtype=np.int32,
            minimum=0,
            maximum=6,
            name="observation",
        )
        self._reward_spec = array_spec.ArraySpec(
            shape=(), dtype=np.float32, name="reward"
        )
        self.initial_states = [0] * self.players
        self.current_round = 1
        self.num_round = num_round
        self.global_state_machine = multi_sm
        self.state_machine = self.global_state_machine[index]
        self.crash_nodes = set()

        self.states = None
        self.prev_messages = None
        self.is_training = is_training
        self.encode_history = is_history
        self._done = False

        self._backup = {} # backup the state variables when store() is called

    def action_state_map(self, action):
        assert State(action).value == action
        return State(action).value

    def action_spec(self):
        return self._action_spec

    def observation_spec(self):
        return self._observation_spec

    def reward_spec(self):
        return self._reward_spec

    def my_reset(self):
        self.is_crash = False
        self.initial_states = [0] * self.players
        self.current_round = 1
        self.state_machine.reset()
        self.crash_nodes = set()
        self.states = None
        self.prev_messages = None
        self._done = False

    def crash(self):
        self.is_crash = True

    def transit(self, action):
        self.state_machine.transit(action)

    def store(self):
        """Store the current values of fields I want to save"""
        self._backup = {
            "is_crash": self.is_crash,
            "current_round": self.current_round,
            "crash_nodes": self.crash_nodes.copy(),
            "states": self.states[:],
            "prev_messages": self.prev_messages[:],
            "_done": self._done,
        }

    def restore(self):
        """Restore the saved values"""
        if not self._backup:
            raise ValueError("No backup to restore")
        for name, value in self._backup.items():
            setattr(self, name, value)
        self._backup = {}

    def _reset(self):
        return ts.restart(
            np.array(self.states, dtype=np.int32), reward_spec=self._reward_spec
        )

    def _step(self, action):
        this_func = "PBENV: step"
        log(this_func, 2, f"{self.states}")
        reward = self.reward()
        self.current_round += 1
        if self.is_crash and self.state_machine.final_decision is None:
            reward = 0
        if self._done:
            return ts.termination(
                np.array(self.states, dtype=np.int32),
                np.array(reward, dtype=np.float32),
                outer_dims=(),
            )
        else:
            return ts.transition(
                np.array(self.states, dtype=np.int32),
                np.array(reward, dtype=np.float32),
                discount=1.0,
                outer_dims=(),
            )

    def reward(self):
        this_func = f"PrimaryBackupEnv_reward: Node {self.idx}"
        if not self._done:
            log(
                this_func,
                2,
                f"Protocol is not done. Current round is {self.current_round}, no rewards",
            )
            return 0
        if self.is_crash and self.state_machine.final_decision is None:
            return 0

        log(this_func, 2, f"Current round is {self.current_round}")
        log(this_func, 2, f"Initial states: {self.initial_states}")
        transitions = self.state_machine.get_transitions()
        my_decision = self.state_machine.final_decision
        all_decisions = [sm.final_decision for sm in self.global_state_machine]
        one_cnt = all_decisions.count(State.One.value)
        zero_cnt = all_decisions.count(State.Zero.value)
        majority_decision = State.One.value if one_cnt > zero_cnt else State.Zero.value
        majority_decision_cnt = one_cnt if one_cnt > zero_cnt else zero_cnt
        majority = (
            1
            if self.initial_states.count(State.LocalOne.value)
            >= self.initial_states.count(State.LocalZero.value)
            else 0
        )
        log(this_func, 2, f"Transitions: {transitions}")
        log(this_func, 2, f"My Decision: {my_decision}")

        # R1:Cannot change decision
        if State.Zero.value in transitions[1:] and State.One.value in transitions[1:]:
            log(this_func, 2, "Changed decisions, negative rewards")
            return REWARDS["Bad"]

        # R2: The decision doesn't exist in the initial states
        if my_decision is not None:
            if (
                self.initial_states.count(State.LocalZero.value) == self.players
                and my_decision == State.One.value
            ):
                log(
                    this_func,
                    2,
                    "Decision doesn't exist in the initial states, negative rewards",
                )
                return REWARDS["Bad"]
            if (
                self.initial_states.count(State.LocalOne.value) == self.players
                and my_decision == State.Zero.value
            ):
                log(
                    this_func,
                    2,
                    "Decision doesn't exist in the initial states, negative rewards",
                )
                return REWARDS["Bad"]

        # R3: There is no decision at the end
        if my_decision is None:
            log(this_func, 2, "No decision at the end, negative rewards")
            return REWARDS["Bad"]

        # R4: Decision conflicts
        # my_decision and majority_decision should be ONE or ZERO when reach this point
        for i, decision in enumerate(all_decisions):
            if decision is None:
                continue
            if my_decision != decision:
                return REWARDS["Bad"]

        # R5: Only make decision at one round
        if transitions.count(State.Zero.value) > 1 or transitions.count(State.One.value) > 1:
            log(this_func, 2, "Make decision at more than one round, negative rewards")
            return REWARDS["Bad"]

        return REWARDS["Good"][0]
