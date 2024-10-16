import numpy as np

from tf_agents.environments import py_environment

from tf_agents.specs import array_spec
from tf_agents.trajectories import time_step as ts

from config import REWARDS
from atomic_commit.State import State
from utils import log


class AtomicCommitSMEnv(py_environment.PyEnvironment):
    def __init__(self, players, index, num_round, multi_sm, is_training=True):
        self.idx = index
        self.is_crash = False
        self.players = players
        self.obs_shape = players * 2
        self._action_spec = array_spec.BoundedArraySpec(
            shape=(), dtype=np.int32, minimum=0, maximum=2, name="action"
        )
        # Input: collect current states of all other state machines, message could be lost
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
        self._done = False

    def action_state_map(self, action):
        assert State(action).value == action
        return State(action).value

    def action_spec(self):
        return self._action_spec

    def observation_spec(self):
        return self._observation_spec

    def reward_spec(self):
        return self._reward_spec

    def get_cur_state(self):
        if self.is_crash:
            return State.Crash.value
        return self.state_machine.get_cur_state()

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

    def _reset(self):
        return ts.restart(
            np.array(self.states, dtype=np.int32), reward_spec=self._reward_spec
        )

    def _step(self, action):
        this_func = "ACENV: step"
        log(this_func, f"{self.states}")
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
        this_func = "AtomicCommitSMEnv_reward"
        if self.current_round == 1:
            log(this_func, "Current round is 1, no rewards")
            return 0

        log(this_func, f"Current round is {self.current_round}")
        log(this_func, f"Initial states: {self.initial_states}")
        all_commits = all(s == State.LocalCommit.value for s in self.initial_states)
        any_abort = any(s == State.LocalAbort.value for s in self.initial_states)
        transitions = self.state_machine.get_transitions()
        my_decision = self.state_machine.final_decision
        all_decisions = [sm.final_decision for sm in self.global_state_machine]
        log(this_func, f"Transitions: {transitions}")
        log(this_func, f"My Decision: {my_decision}")

        # R1: Cannot change action from abort->commit or commit -> abort
        if State.Abort.value in transitions and State.Commit.value in transitions:
            log(this_func, "change action, negative rewards")
            return REWARDS["Bad"]

        # R2: If all initial states are LocalCommit and no crash, should COMMIT
        if all_commits:
            if State.Commit.value in transitions and len(self.crash_nodes) == 0:
                log(
                    this_func, "all localcommits and no crash: Commit, positive rewards"
                )
                return REWARDS["Good"][0]
            if State.Abort.value in transitions and len(self.crash_nodes) == 0:
                log(this_func, "all localcommits and no crash: Abort, negative rewards")
                return REWARDS["Bad"]

        # R3: If there is localabort in initial states, should not commit
        if any_abort:
            if State.Commit.value in transitions:
                log(this_func, "There is localabort but Commit: negative rewards")
                return REWARDS["Bad"]
            if State.Abort.value in transitions and len(self.crash_nodes) == 0:
                log(
                    this_func,
                    "There is localabort and no crash, Abort: positive rewards",
                )
                return REWARDS["Good"][0]

        # R4: should have decision if there is no crash
        if my_decision is None:
            log(this_func, "no decision")
            if self.is_training:
                log(this_func, "no decision, neutral rewards")
                return REWARDS["Neutral"]
            else:
                # This is for evaluation. If there is crashing, it's okay to do nothing at both rounds. Otherwise,
                # it should have decision
                if len(self.crash_nodes) > 0:
                    return REWARDS["Good"][0]
                else:
                    return REWARDS["Bad"]

        # R5: Decision conflicts
        for i, decision in enumerate(all_decisions):
            if decision is None:
                continue
            if my_decision != decision:
                log(
                    this_func,
                    f"My Decision: {my_decision}, Node {i} decision: {decision}."
                    f"Decision conflicts, negative rewards",
                )
                return REWARDS["Bad"]

        return REWARDS["Good"][0]
