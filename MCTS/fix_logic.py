from StateActionTracker import StateActionStack


def find_closest_valid_pair(prob_vector, threshold, max_diff=0.1, dominance_margin=0.05):
    """
    Find the closest pair of valid probabilities, avoiding dominated pairs.

    Args:
        prob_vector (list of float): The input probability vector.
        threshold (float): Only probabilities above this are valid.
        max_diff (float): Required closeness between selected pair.
        dominance_margin (float): How close both values must be to the global max to be considered.

    Returns:
        tuple or None: ((index1, prob1), (index2, prob2)) or None if no good pair found.
    """
    # Filter valid probabilities
    valid_probs = [(i, p) for i, p in enumerate(prob_vector) if p > threshold]
    if len(valid_probs) < 2:
        return None

    p_max = max(p for _, p in valid_probs)
    best_pair = None
    min_diff = float("inf")

    for i in range(len(valid_probs)):
        for j in range(i + 1, len(valid_probs)):
            idx1, p1 = valid_probs[i]
            idx2, p2 = valid_probs[j]
            diff = abs(p1 - p2)

            # Both values must be within dominance_margin of p_max
            if p_max - p1 > dominance_margin or p_max - p2 > dominance_margin:
                continue

            if diff < min_diff and diff <= max_diff:
                min_diff = diff
                best_pair = ((idx1, p1), (idx2, p2)) if p1 > p2 else ((idx2, p2), (idx1, p1))

    return best_pair


def fix(num_round, dfs_tracker, players, states, policy_outputs, actions, lost_value):
    """
    Fix actions to some specific states that meet criteria

    :param mcts: MCTS object
    :param env_mgr: EnvManager object
    :param states: list of states of all rounds
    :param policy_outputs: list of policy training traget of all rounds after MCTS
    """
    fixed = False

    for round in range(num_round):
        for i in range(players):
            if actions[round][i] is lost_value:
                continue
            fixed = fix_close_prob(dfs_tracker, states[round][i], policy_outputs[round][i])
            if fixed:
                return fixed
    return fixed


# Current design, fix actions with close probablities
def fix_close_prob(dfs_tracker: StateActionStack, state, policy_output):
    fix_pair = find_closest_valid_pair(policy_output, threshold=0.2, max_diff=0.1, dominance_margin=0.05)
    if fix_pair is not None:
        dfs_tracker.push_state(state, {fix_pair[0][0], fix_pair[1][0]})
        dfs_tracker.set_fixing_action(state, fix_pair[0][0])
    return fix_pair is not None


def unfix(num_round, dfs_tracker: StateActionStack, players, states, rewards, actions, lost_value):
    unfix_states = []
    for round in range(num_round):
        for i in range(players):
            if actions[round][i] is lost_value:
                continue
            if rewards[i] < 0 and dfs_tracker.is_fixed(states[round][i]):
                unfix_states.append(states[round][i])
    if len(unfix_states) == 0:
        return False
    unfix_key = dfs_tracker.find_latest_key(unfix_states)
    dfs_tracker.mark_explored(unfix_key, dfs_tracker.get_fixing_action(unfix_key))  # Mark the action as explored
    next_action = dfs_tracker.pop_next_unexplored_action(unfix_key)
    if next_action is not None:
        dfs_tracker.set_fixing_action(unfix_key, next_action)
    else:
        dfs_tracker.pop_specific_key(unfix_key)

    return len(unfix_states) > 0
