from enum import Enum

class Act(Enum):
    DoNothing = 0
    ExecuteCS = 1

class Status(Enum):
    NoNeed = 2
    WantsCS = 3


def validate(env, actions, states):
    rewards = [0] * env.players
    nodes_in_cs = [i for i, v in enumerate(actions) if v == Act.ExecuteCS.value]
    nodes_need_cs = [i for i, v in enumerate(states[0][1:]) if v == Status.WantsCS.value]

    for i in nodes_need_cs:
        if i in nodes_in_cs:
            # If the node needed the CS and entered it, provide reward
            rewards[i] = 1

    for i in nodes_in_cs:
        if i not in nodes_need_cs:
            # If the node did not need the CS but entered the CS, negative reward
            rewards[i] = -1

    if len(nodes_in_cs) > 1:
        for n in nodes_in_cs:
            # If there are multiple nodes in the CS, provide each with a negative reward
            rewards[n] = -1

    if len(nodes_in_cs) == 0:
        for i in range(env.players):
            if i in nodes_need_cs:
                # If there aren't any nodes in the CS, then penalize each node that needed the
                # CS, but did nothing
                rewards[i] = -1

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
