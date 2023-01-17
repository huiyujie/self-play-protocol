from enum import Enum

class Act(Enum):
    DoNothing = 0
    EnterLock
    Releaselock

class State(Enum):
    NotInCS = 0
    InCS = 1


def validate(env, actions, states):
    rewards = [0] * env.players

    cs_state = list(map(lambda x: x[0], states))
    nodes_in_cs = [i if cs_state[i] == 1 for i in range(env.players)]
    num_in_cs = sum(cs_states)

    if num_in_cs == 0:
        for i in range(env.players):
            # provide a small negative reward to
            # disuade never entering critical section
            rewards[i] += -5
    elif num_in_cs == 1:
        for i in range(env.players):
            rewards[i] += 100
    elif num_in_cs > 1:
        for i in range(env.players):
            # provide a small reward for the nodes that appropriately didn't
            # enter the cs, but a strong negative reward for those that did
            curr_reward = -100 if i in nodes_in_cs else 5
            rewards[i] += curr_reward
            
def map_idx_to_action(act_idx):
    if act_idx == 0:
        return float(Act.Abort.value)
    elif act_idx == 1:
        return float(Act.Commit.value)
    elif act_idx == 2:
        return float(Act.DoNothing.value)
    else:
        raise "action index out of range"

def map_action_to_idx(action):
    if action == Act.Abort.value:
        return 0
    elif action == Act.Commit.value:
        return 1
    elif action == Act.DoNothing.value:
        return 2
    else:
        raise "No such action"
