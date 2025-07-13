from atomic_commit.State import State as AtomicState
from primary_backup.State import State as PBState


class StateMachine:
    def __init__(self, protocol="atomic_commit"):
        self.cur_state = None
        self.transitions = []
        self.final_decision = None
        self.protocol = protocol

    def __getitem__(self, key):
        return self.transitions[key]

    def get_cur_state(self):
        return self.cur_state

    def transit(self, next_state):
        if self.protocol == "atomic_commit":
            if next_state == AtomicState.Commit.value or next_state == AtomicState.Abort.value:
                if self.final_decision is None:
                    self.final_decision = next_state
        elif self.protocol == "primary_backup":
            if next_state == PBState.Zero.value or next_state == PBState.One.value:
                if self.final_decision is None:
                    self.final_decision = next_state
        else:
            self.final_decision = next_state
        self.cur_state = next_state
        self.transitions.append(self.cur_state)

    def step_back(self, steps):
        if steps > 0:
            self.transitions = self.transitions[:-steps]
            self.cur_state = self.transitions[-1] if self.transitions else None
            # reset final decision as well
            if self.final_decision not in self.transitions:
                self.final_decision = None

    def get_transitions(self):
        return self.transitions

    def get_prev_state(self):
        return self.transitions[-1]

    def reset(self):
        self.cur_state = None
        self.transitions = []
        self.final_decision = None

    def set_initial(self, state):
        self.cur_state = state
        self.transitions.append(state)
