from typing import List
from primary_backup.State import State as PBState


def are_prob_close(
    policy: List[float], action_1: int, action_2: int, threshold: float = 0.1
) -> bool:
    if not (0 <= action_1 < len(policy) and 0 <= action_2 < len(policy)):
        raise ValueError(
            "Action indices must be within the range of probabilities list."
        )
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


def fix(mcts, env_mgr, states, policy_outputs):
    for i in range(env_mgr.players):
        if i in env_mgr.get_alive_nodes():
            fix_close_prob(
                mcts, states[-1][i], policy_outputs[-1][i]
            )  # Only fix the last round


# Old design, fix whenever get positive rewards
def fix_positive_rewards(mcts, players, states, policy_output, actions, rewards):
    for i in range(players):
        # round = current_round # Only fix the last round
        for round in range(len(states)):
            if rewards[i] > 0:
                mcts.set_simulation_result(states[round][i], actions[round][i])
            elif rewards[i] < 0:
                mcts.reset_simulation_result(states[round][i])


# Current design, fix actions with close probablities
def fix_close_prob(mcts, state, policy_output):
    is_close, fix_action = are_prob_close(
        policy_output, PBState.Zero.value, PBState.One.value, threshold=0.1
    )
    if is_close:
        mcts.set_simulation_result(state, fix_action)


def unfix_logic():
    pass
