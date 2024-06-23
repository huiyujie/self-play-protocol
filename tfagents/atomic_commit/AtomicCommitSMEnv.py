import numpy as np

from tf_agents.environments import py_environment

from tf_agents.specs import array_spec
from tf_agents.trajectories import time_step as ts

from config import REWARDS, IS_ENCODED_HISTORY
from atomic_commit.State import State
from utils import log

class AtomicCommitSMEnv(py_environment.PyEnvironment):
    def __init__(self, players, index, multi_sm):
    # def __init__(self, players, index, multi_sm, conf):
        self.idx = index
        self.is_crash = False
        self.players = players
        if IS_ENCODED_HISTORY:
            self.obs_shape = players + 1
        else:
            self.obs_shape = players
        self.conf = None
        # action: transition to any states
        #TODO: Real action space is [1,3]
        self._action_spec = array_spec.BoundedArraySpec(shape=(), dtype=np.int32, minimum=0, maximum=2, name="action")
        # Input: collect current states of all other state machines, message could be lost
        self._observation_spec = array_spec.BoundedArraySpec(shape=(self.obs_shape, ), dtype=np.int32,
                                                             minimum=0, maximum=7, name="observation")
        self._reward_spec = array_spec.ArraySpec(shape=(), dtype=np.float32, name="reward")
        # Initial input of all State Machines
        self.initial_states = [0] * self.players
        self.current_round = 1
        self.global_state_machine = multi_sm
        self.state_machine = self.global_state_machine[index]
        self.crash_nodes = set()
        # Vectors that should be exposure to tf_agent policies
        self.states = None
        self._done = False
        self.is_conflict = False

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
        self._done = False
        self.is_conflict = False

    def crash(self):
        self.is_crash = True

    def has_decision(self):
        return self.state_machine.final_decision is not None

    def transit(self, action):
        self.state_machine.transit(action)

    def pad_initial_state(self):
        output = [0] * self.players
        output[self.idx] = self.initial_states[self.idx]
        return output

    def _reset(self):
        return ts.restart(np.array(self.states, dtype=np.int32),
                          reward_spec=self._reward_spec)

    def _step(self, action):
        this_func = "step"
        log(this_func, f"{self.states}")
        reward = self.reward()
        self.current_round += 1
        if self.is_crash and self.state_machine.final_decision is None:
            reward = 0
        if self._done:
            return ts.termination(np.array(self.states, dtype=np.int32), np.array(reward, dtype=np.float32),
                                     outer_dims=())
        else:
            return ts.transition(np.array(self.states, dtype=np.int32), np.array(reward, dtype=np.float32),
                                    discount=1.0, outer_dims=())

    def reward(self):
        this_func = "AtomicCommitSMEnv_reward"
        reward = 0
        log(this_func, f"Initial states: {self.initial_states}")
        all_commits = all(s == State.LocalCommit.value for s in self.initial_states)
        any_abort = any(s == State.LocalAbort.value for s in self.initial_states)
        transitions = self.state_machine.transitions
        my_decision = self.state_machine.final_decision
        log(this_func, f"node {self.idx} transitions: {transitions}")
        log(this_func, f"all_commits: {all_commits}, any_abort: {any_abort}")



        if self.current_round == 1:
            pass

        if self.current_round == 2:
            for i in range(self.players):
                if i is not self.idx:
                    if self.global_state_machine[i].final_decision is not None and my_decision is not None:
                        if self.global_state_machine[i].final_decision is not my_decision:
                            # print(f"my_decision: {my_decision}")
                            # print(f"other decision: {self.global_state_machine[i].final_decision}")
                            log(this_func, "conflict decision")
                            self.is_conflict = True
                            return REWARDS["Bad"]

            # local reward
            # Cannot change action from abort->commit or commit -> abort
            if State.Abort.value in transitions and State.Commit.value in transitions:
                log(this_func, f"change action")
                return REWARDS["Bad"]

            if transitions.count(State.Abort.value) > 1:
                log(this_func, f"Abort twice")
                return REWARDS["Bad"]

            if transitions.count(State.Commit.value) > 1:
                log(this_func, f"Commit twice")
                return REWARDS["Bad"]

            # if State.DoNothingCommit.value in transitions and State.DoNothingAbort.value in transitions:
            #     log(this_func, f"conflict do nothing")
            #     return -1
            # if transitions[-1] == State.LocalCommit.value or transitions[-1] == State.LocalAbort.value:
            #     return -1

            # Cannot change action back to local action
            # if transitions[-2] == State.Abort.value or transitions[-2] == State.Commit.value:
            #     if transitions[-1] == State.LocalCommit.value or transitions[-1] == State.LocalAbort.value:
            #         return -1

            # if all initial states are Commit
            if all_commits:
                if State.Commit.value in transitions and len(self.crash_nodes) == 0:
                    log(this_func, "all commits and no crash: Commit")
                    reward = REWARDS["Good"][0]
                if State.Abort.value in transitions and len(self.crash_nodes) == 0:
                    log(this_func, "all commits and no crash: abort")
                    return REWARDS["Bad"]

            # if there is abort in initial states, should not commit
            if any_abort:
                if State.Commit.value in transitions:
                    log(this_func, "any abort: Commit")
                    return REWARDS["Bad"]
                if State.Abort.value in transitions and len(self.crash_nodes) == 0:
                    log(this_func, "any abort: Abort")
                    reward = REWARDS["Good"][0]

            # do nothing at both round:
            # if transitions[-1] == State.DoNothingCommit.value and transitions[-2] == State.DoNothingCommit.value:
            #     log(this_func, f"do nothing at both round")
            #     return -0.5
            # if transitions[-1] == State.DoNothingAbort.value and transitions[-2] == State.DoNothingAbort.value:
            #     log(this_func, f"do nothing at both round")
            #     return -0.5
            # if State.DoNothingCommit.value in transitions and State.DoNothingAbort.value in transitions:
            #     log(this_func, f"conflict do nothing exist at the same time")
            #     return Bad
            # should have decision
            if self.state_machine.final_decision is None:
                log(this_func, "no decision")
                return REWARDS["Neutral"]
            # check conflict between final decisions

        return reward