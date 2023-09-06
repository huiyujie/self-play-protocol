from enum import Enum

class State(Enum):
    # LocalAbort = 0
    # LocalCommit = 1
    Commit = 1
    Abort = 2
    DoNothingCommit = 3
    Lost_R1 = 4
    Lost_R2 = 5
    LocalAbort = 6
    LocalCommit = 7
    Dummy = 0

meanings = {
    0: "Dummy",
    1: "Commit",
    2: "Abort",
    3: "DoNothing",
    4: "Lost(R1)",
    5: "Lost(R2)",
    6: "Local abort",
    7: "Local commit",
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