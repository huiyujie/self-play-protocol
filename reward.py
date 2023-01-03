from enum import Enum


class Act(Enum):
    Abort = 0
    Commit = 1
    DoNothing = 2

class Stat(Enum):
    Abort = 0
    Commit = 1
    Crash = 2

def validate(env, actions, states):
    rewards = [0] * env.players
    if env.current_round == 1:
        for i in range(env.players):
            if i == env.node_crash:
                continue
            # if sum(env.initial_states) == env.players:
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
            if sum(env.initial_states) == env.players:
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