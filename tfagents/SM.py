from enum import Enum

class State(Enum):
    Lost = 4
    # LocalAbort = 0
    # LocalCommit = 1
    Commit = 0
    Abort = 1
    DoNothingCommit = 2
    DoNothingAbort = 3
    LocalAbort = 5
    LocalCommit = 6
    Dummy = 7

meanings = {
    0: "Commit",
    1: "Abort",
    2: "Do nothing",
    3: "Do nothing (Should not happen)",
    4: "Lost",
    5: "Local abort",
    6: "Local commit"
}

class StateMachine():
    def __init__(self):
        self.cur_state = None
        self.transitions = []
        self.final_decision = None

    def __getitem__(self, key):
        return self.transitions[key]

    def get_cur_state(self):
        return self.cur_state

    def transit(self, next_state):
        if next_state == State.Commit.value or next_state == State.Abort.value:
            if self.final_decision is None:
                self.final_decision = next_state
        self.cur_state = next_state
        self.transitions.append(self.cur_state)

    def get_transitions(self):
        return self.transitions

    def reset(self):
        self.cur_state = None
        self.transitions = []
        self.final_decision = None

    def set_initial(self, state):
        self.cur_state = state
        self.transitions.append(state)