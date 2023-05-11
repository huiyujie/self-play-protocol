


from SM import StateMachine
from AtomicCommitSMEnv import AtomicCommitSMEnv

'''
Warpper that contain multiple state machines.
Each state machine belongs to one Environment
Before training, initialize this instance once and then 
each instance of AtomicCommitSMEnv should have the reference 
of this instance
'''
class MultiStateMachine():
    def __init__(self, players):
        self.sm_vector = [StateMachine() for i in range(players)]
        self.players = players

    def __getitem__(self, key):
        return self.sm_vector[key]

    def transit(self, idx, state):
        self.sm_vector[idx].transit(state)

    def get_cur_state(self, idx):
        return self.sm_vector[idx].get_cur_state()

    def get_transitions(self, idx):
        return self.sm_vector[idx].get_transitions()






# Some test
if __name__ == "__main__":
    msm = MultiStateMachine(3)

    env = AtomicCommitSMEnv(3, 0, msm)
    msm.transit(0, 2)
    env.transit(5)
    print(env.state_machine.get_transitions())
    print(msm.get_transitions(0))
    print(msm.get_cur_state(0))
    for sm in msm:
        print(sm.get_cur_state())
    env.my_reset()
    print(msm.get_cur_state(0))
    print(env.state_machine.get_transitions())
    print(msm.get_transitions(0))
