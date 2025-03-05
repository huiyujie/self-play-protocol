from typing import List
from StateActionTracker import StateActionStack
from primary_backup.State import State as PBState


def are_prob_close(policy: List[float], action_1: int, action_2: int, threshold: float = 0.1) -> bool:
    if not (0 <= action_1 < len(policy) and 0 <= action_2 < len(policy)):
        raise ValueError("Action indices must be within the range of probabilities list.")
    is_close = abs(policy[action_1] - policy[action_2]) <= threshold
    higher_action = action_1 if policy[action_1] > policy[action_2] else action_2
    return is_close, higher_action


"""
Fix actions to some specific states that meet criteria

:param mcts: MCTS object
:param env_mgr: EnvManager object
:param states: list of states of all rounds
:param policy_outputs: list of policy training traget of all rounds after MCTS
"""


def fix(num_round, dfs_tracker, env_mgr, states, policy_outputs, actions):
    # If only one player is alive, no need to fix
    fixed = False

    for round in range(num_round):
        for i in range(env_mgr.players):
            if actions[round][i] is PBState.Lost.value:
                continue
            if round == num_round - 1:  # Last round
                fix_condition = fix_close_prob(
                    dfs_tracker, states[round][i], policy_outputs[round][i], PBState.Zero.value, PBState.One.value
                )
            else:
                fix_condition = fix_close_prob(
                    dfs_tracker,
                    states[round][i],
                    policy_outputs[round][i],
                    PBState.DoNothing_Zero.value,
                    PBState.DoNothing_One.value,
                )
            if fix_condition:
                return True

    return fixed


def unfix(num_round, dfs_tracker: StateActionStack, env_mgr, states, rewards, actions):
    unfix_states = []
    for round in range(num_round):
        for i in range(env_mgr.players):
            if actions[round][i] is PBState.Lost.value:
                continue
            if rewards[i] < 0 and dfs_tracker.is_fixed(states[round][i]):
                unfix_states.append(states[round][i])
    unfix_key = dfs_tracker.find_latest_key(unfix_states)
    dfs_tracker.mark_explored(unfix_key, dfs_tracker.get_fixing_action(unfix_key))  # Mark the action as explored
    next_action = dfs_tracker.pop_next_unexplored_action(unfix_key)
    if next_action is not None:
        dfs_tracker.set_fixing_action(unfix_key, next_action)
    else:
        dfs_tracker.pop_specific_key(unfix_key)

    return len(unfix_states) > 0


# [DEPRECATED] Old design, fix whenever get positive rewards
def fix_positive_rewards(mcts, players, states, policy_output, actions, rewards):
    for i in range(players):
        # round = current_round # Only fix the last round
        for round in range(len(states)):
            if rewards[i] > 0:
                mcts.set_simulation_result(states[round][i], actions[round][i])
            elif rewards[i] < 0:
                mcts.reset_simulation_result(states[round][i])


# Current design, fix actions with close probablities
def fix_close_prob(dfs_tracker: StateActionStack, state, policy_output, action_1, action_2):
    is_close, fix_action = are_prob_close(policy_output, action_1, action_2, threshold=0.1)
    if is_close:
        dfs_tracker.push_state(state, {action_1, action_2})
        dfs_tracker.set_fixing_action(state, fix_action)
    return is_close
