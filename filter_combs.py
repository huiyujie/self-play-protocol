from generate_combs import CrashInfo, Info, generate_all_combs


def filter_combs(initial, state, all_combs: list[Info], lost_value):
    """
    Filter initial state based on initial value and one of state received during simulation
    Based on the received state, we can determine all potential pattern that lead to this state.
    We can filter out all combs based on Lost value in the receiving states. The lost value means
    the node crashed at either that round or any previous rounds.
    E.g.,
    We received state [1, 2, 2, 2, 4], then we need to filter out all combs that
    node 3 crashed at either round 0 or round 1.
    """
    # Example filtering logic (to be replaced with actual logic)
    filtered_combs = []
    round = state[0]
    crashed_nodes = [i - 1 for i in range(1, len(state)) if state[i] == lost_value]
    alive_nodes = [i - 1 for i in range(1, len(state)) if state[i] != lost_value]
    for i, comb in enumerate(all_combs):
        if comb.get_init() == initial:
            # Lost received at this round means this node can crash at any previous rounds including this round
            acc_crashed_nodes = []
            for r in range(round + 1):
                info: CrashInfo = comb.get_crash_info(r)
                acc_crashed_nodes.extend(info.crash)
            # All other messages received at this round mean these nodes have to be alive at previous round
            prev_info: CrashInfo = comb.get_crash_info(round - 1)
            if all(node in prev_info.alive for node in alive_nodes):
                if crashed_nodes:
                    if all(node in acc_crashed_nodes for node in crashed_nodes):
                        filtered_combs.append(i)
                else:
                    filtered_combs.append(i)

    return filtered_combs


def filter_combs_by_initial_states(initials, all_combs: list[Info]):
    """
    Filter all combinations based on initial state.
    """
    filtered_combs = []
    for i, comb in enumerate(all_combs):
        if comb.get_init() in initials:
            filtered_combs.append(i)
    return filtered_combs


if __name__ == "__main__":
    all_combs = generate_all_combs(players=4, num_round=3)
