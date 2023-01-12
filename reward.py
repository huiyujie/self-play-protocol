from enum import Enum

'''
    Digits for Action:
    -1: Abort
    1: Commit
    2: Do nothing
    3: Crash
    
    Digits in state/message:
    0: no information (fill unneeded positions)
    -1: abort
    1：commit
    3: Message lost
'''

class Act(Enum):
    Abort = -1
    Commit = 1
    DoNothing = 2
    Lost = 3

class Stat(Enum):
    Dummy = 0
    Abort = -1
    Commit = 1
    Lost = 3 # skip 2 to differentiate message loss and DoNothing

def validate(env, actions, states):
    rewards = [0] * env.players
    if env.current_round == 1:
        for i in range(env.players):
            if i == env.node_crash:
                continue
            # if all(s == Stat.Commit.value for s in env.initial_states):
            #     if actions[i] == Act.Commit.value:
            #         rewards[i] = max(rewards[i], 20)

    # Rules for the 2nd round
    if env.current_round == 2:
        for i in range(env.players):
            if i == env.node_crash:
                continue
            if env.node_crash != -1 and actions[i] == Act.Abort.value:
                rewards[i] = max(rewards[i], 50)

            if env.node_crash != -1 and env.prev_action[i] == Act.Abort.value:
                rewards[i] = max(rewards[i], 50)

            # Cannot change action from commit->abort
            if env.prev_action[i] == Act.Commit.value and actions[i] == Act.Abort.value:
                rewards[i] = -100
                continue
            # Cannot change action from abort->commit
            if env.prev_action[i] == Act.Abort.value and actions[i] == Act.Commit.value:
                rewards[i] = -100
                continue

            # if all initial states are Commit
            if all(s == Stat.Commit.value for s in env.initial_states):
                if actions[i] == Act.Commit.value or env.prev_action[i] == Act.Commit.value:
                    rewards[i] = max(rewards[i], 50)

            # if you see Abort in initial, then should not commit
            if Stat.Abort.value in env.initial_states:
                if actions[i] == Act.Commit.value or env.prev_action[i] == Act.Commit.value:
                    rewards[i] = -100
                    continue
                if actions[i] == Act.Abort.value or env.prev_action[i] == Act.Abort.value:
                    rewards[i] = max(rewards[i], 50)

            # Should not do nothing at both rounds
            if env.prev_action[i] == Act.DoNothing.value and actions[i] == Act.DoNothing.value:
                rewards[i] = -50
                continue

        # No conflicts action based on their final decisions
        if env.node_crash != -1:
            env.final_decision.pop(env.node_crash)
        if len(set(env.final_decision)) != 1:
            for i in range(env.players):
                rewards[i] = -100

    return rewards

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
