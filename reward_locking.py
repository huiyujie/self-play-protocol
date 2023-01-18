from enum import Enum

class Act(Enum):
    DoNothing = 0
    ExecuteCS = 1

class Status(Enum):
    NotInCS = 0
    InCS = 1


def validate(env, actions, states):
    rewards = [0] * env.players
    nodes_in_cs = list(map(lambda x: x[0], filter(lambda x: x[1] == 1, enumerate(env.node_status))))
    num_in_cs = len(nodes_in_cs)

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

    return rewards
            
def map_idx_to_action(act_idx):
    if act_idx == 0:
        return float(Act.DoNothing.value)
    elif act_idx == 1:
        return float(Act.ExecuteCS.value)
    else:
        raise "action index out of range"

def map_action_to_idx(action):
    if action == Act.DoNothing.value:
        return 0
    elif action == Act.ExecuteCS.value:
        return 1
    else:
        raise "No such action"
