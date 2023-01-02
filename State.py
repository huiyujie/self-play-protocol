import copy
from enum import Enum

from test_input import TestInput


class Act(Enum):
    Abort = 0
    Commit = 1
    DoNothing = 2

class Stat(Enum):
    Abort = 0
    Commit = 1
    Crash = 2

class State():
    def __init__(self, players):

        # Initial state before any failures happen
        self.initial_states = [0] * players

        # Current round: 1 or 2
        self.current_round = 1

        # Action for 1st round
        self.prev_action = [0] * players

        # Action for both 2 rounds if one of them is DoNothing
        self.final_decision = [0] * players

        # Index of crashed node, -1 for no crash
        self.node_crash = -1

        # Number of servers
        self.players = players

    # Set states before evaluation
    def set_all(self, test: TestInput):
        self.initial_states = test.initial_states
        self.node_crash = test.node_crash
        return test.states


    '''
        Take action and step to next state
        Args:
            states: states of each node. e.g., ["101(x)", "101", "x01"].
                    Can get from TestInput and pass by a parameter to this function
            actions: action of each node. e.g., [0,1,1] means [abort, commit, commit], 'x' means crashed node
        Return:
            
    '''
    def step(self, actions, states):
        done = False

        if self.current_round == 1:
            rewards = self.validate(actions, states)
            if self.node_crash != -1: states[self.node_crash] = 'x' * self.players

            tmp_states = copy.deepcopy(states)
            for i in range(self.players):
                tmp_states[i] += str(actions[i])
            next_state = [''.join(tmp_states)]
            for i in range(self.players - 1):
                next_state.append(next_state[0])

            if self.node_crash != -1: next_state[self.node_crash] += '(x)'
            self.current_round += 1
            self.prev_action = actions

        elif self.current_round == 2:
            for i in range(self.players):
                if i == self.node_crash: continue
                if actions[i] == Act.DoNothing.value: self.final_decision[i] = self.prev_action[i]
                else: self.final_decision[i] = actions[i]
            rewards = self.validate(actions, states)
            next_state = []
            done = True

        return next_state, rewards, done, []

    def validate(self, actions, states):

        rewards = [0] * self.players
        if self.current_round == 1:
            for i in range(self.players):
                if i == self.node_crash:
                    continue
                # if sum(self.initial_states) == self.players:
                #     if actions[i] == Act.Commit.value:
                #         rewards[i] = max(rewards[i], 20)

        # Rules for the 2nd round
        if self.current_round == 2:
            for i in range(self.players):
                if i == self.node_crash:
                    continue
                if self.node_crash != -1 and actions[i] == Act.Abort.value:
                    rewards[i] = max(rewards[i], 50)

                if self.node_crash != -1 and self.prev_action[i] == Act.Abort.value:
                    rewards[i] = max(rewards[i], 50)

                # Cannot change action from commit->abort
                if self.prev_action[i] == Act.Commit.value and actions[i] == Act.Abort.value:
                    rewards[i] = -100
                    continue
                # Cannot change action from abort->commit
                if self.prev_action[i] == Act.Abort.value and actions[i] == Act.Commit.value:
                    rewards[i] = -100
                    continue

                # if all initial states are Commit
                if sum(self.initial_states) == self.players:
                    if actions[i] == Act.Commit.value or self.prev_action[i] == Act.Commit.value:
                        rewards[i] = max(rewards[i], 50)

                # if you see Abort in initial, then should not commit
                if Stat.Abort.value in self.initial_states:
                    if actions[i] == Act.Commit.value or self.prev_action[i] == Act.Commit.value:
                        rewards[i] = -100
                        continue
                    if actions[i] == Act.Abort.value or self.prev_action[i] == Act.Abort.value:
                        rewards[i] = max(rewards[i], 50)

                # Should not do nothing at both rounds
                if self.prev_action[i] == Act.DoNothing.value and actions[i] == Act.DoNothing.value:
                    rewards[i] = -50
                    continue

            # No conflicts action based on their final decisions
            if self.node_crash != -1:
                self.final_decision.pop(self.node_crash)
            if len(set(self.final_decision)) != 1:
                for i in range(self.players):
                    rewards[i] = -100



        return rewards