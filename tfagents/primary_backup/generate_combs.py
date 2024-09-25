import itertools


class PB_input:
    def __init__(self, combs):
        s, crash_r1, alive_r1, r1_comb, crash_r2, alive_r2, r2_comb = combs
        self.initial = s
        self.crash_r1 = crash_r1
        self.alive_r1 = alive_r1
        self.r1_comb = r1_comb
        self.crash_r2 = crash_r2
        self.alive_r2 = alive_r2
        self.r2_comb = r2_comb

    def __hash__(self):
        return hash(
            (
                self.initial,
                tuple(self.crash_r1),
                tuple(self.alive_r1),
                tuple(self.r1_comb),
                tuple(self.crash_r2),
                tuple(self.alive_r2),
                tuple(self.r2_comb),
            )
        )

    def __str__(self):
        return (
            f"initial: {self.initial}, crash_r1: {self.crash_r1}, alive_r1: {self.alive_r1}, r1_comb: {self.r1_comb}, "
            f"crash_r2: {self.crash_r2}, alive_r2: {self.alive_r2}, r2_comb: {self.r2_comb}"
        )

    def get_input(self, round):
        if round == 1:
            return self.crash_r1, self.alive_r1, self.r1_comb
        elif round == 2:
            return self.crash_r2, self.alive_r2, self.r2_comb

    def get_init(self):
        return self.initial


def get_combinations(lst):
    combinations = []
    for r1 in range(len(lst)):  # Include case where no items are selected in round 1
        for round1_selection in itertools.combinations(lst, r1):
            remaining_items_1 = [item for item in lst if item not in round1_selection]
            for r2 in range(
                len(remaining_items_1)
            ):  # Include case where no items are selected in round 2
                for round2_selection in itertools.combinations(remaining_items_1, r2):
                    remaining_items_2 = [
                        item
                        for item in remaining_items_1
                        if item not in round2_selection
                    ]
                    combinations.append(
                        (
                            list(round1_selection),
                            list(round2_selection),
                            remaining_items_1,
                            remaining_items_2,
                        )
                    )
    return combinations


def generate_all_combs(players):
    all_combs = []
    all_initials = range(2**players)
    crash_combs = get_combinations(range(players))
    for comb in crash_combs:
        crash_r1, crash_r2, alive_r1, alive_r2 = comb
        # Only need to consider new crashed nodes at each round,
        # There will be possibilities to receive or not receive messages from new crashed nodes
        # This is all combinations of ONE alive node
        # Example 1:
        # crash_r1 = [0] means node 0 crashed at round 1
        # Receive_r1s = [(0,), (1,)] means alive nodes can receive(1) or not receive(0) messages
        # from crashed node 0
        # Exampe 2:
        # crash_r1 = [0, 1] means node 0 and 1 crashed at round 1
        # Receive_r1s = [(0, 0), (0, 1), (1, 0), (1, 1)] means all combinations that
        # alive nodes can receive(1) or not receive(0) messages
        # Then we can generate all possible combinations of receiving messages from crashed nodes
        # by taking the product of all possible combinations of remaining nodes
        receive_r1s = list(itertools.product([0, 1], repeat=len(crash_r1)))
        receive_r2s = list(itertools.product([0, 1], repeat=len(crash_r2)))

        # This is all combinations of ALL alive nodes
        all_receive_r1s = list(itertools.product(receive_r1s, repeat=len(alive_r1)))
        all_receive_r2s = list(itertools.product(receive_r2s, repeat=len(alive_r2)))

        for r1_comb in all_receive_r1s:
            for r2_comb in all_receive_r2s:
                for init in all_initials:
                    all_combs.append(
                        PB_input(
                            (
                                init,
                                crash_r1,
                                alive_r1,
                                r1_comb,
                                crash_r2,
                                alive_r2,
                                r2_comb,
                            )
                        )
                    )

    return all_combs
    # for alive_comb in all_receive_r1s:
    #     # alive_comb:
    #     assert(len(alive_comb) == len(alive_r1))
    #     print(f"alive_node: {alive_r1}")
    #     print(f"alive_comb: {alive_comb}")
    #     for alive_id, alive_node in enumerate(alive_r1):
    #         for crash_id, crash_node in enumerate(crash_r1):
    #             print(f"alive{alive_node} <- crash{crash_node}: {alive_comb[alive_id][crash_id]}")


# format of r1_comb or r2_comb
# len(r1_comb) == len(alive_r1)
# len(r1_comb[i]) == len(crash_r1)
def read_combs(all_combs):
    for comb in all_combs:
        print("-------------------------------------")
        crash_r1, alive_r1, r1_comb = comb.get_input(1)
        crash_r2, alive_r2, r2_comb = comb.get_input(2)
        print(f"initial: {comb.get_init()}")
        print(f"crash_r1: {crash_r1}")
        print(f"alive_r1: {alive_r1}")
        assert len(r1_comb) == len(alive_r1)
        print(f"r1_comb: {r1_comb}")

        print(f"crash_r2: {crash_r2}")
        print(f"alive_r2: {alive_r2}")
        print(f"r2_comb: {r2_comb}")


def hash_combs(initial, crash_r1, receive_r1, crash_r2, receive_r2):
    pass


if __name__ == "__main__":
    all_combs = generate_all_combs(3)
    print(len(all_combs))
    # print(all_combs)
