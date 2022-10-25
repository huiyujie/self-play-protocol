def create_test_inputs():
    ret = []
    ret.append(TestInput(["111", "111", "111"], [1, 1, 1], -1))
    ret.append(TestInput(["111(x)", "111", "111"], [1, 1, 1], 0))
    ret.append(TestInput(["111", "111x", "1x1"], [1, 1, 1], 1))
    ret.append(TestInput(["1x1", "111(x)", "1x1"], [1, 1, 1], 1))
    ret.append(TestInput(["1x1", "101(x)", "1x1"], [1, 0, 1], 1))
    ret.append(TestInput(["1x1", "101(x)", "1x1"], [1, 0, 1], 1))
    ret.append(TestInput(["110", "11x", "110(x)"], [1, 1, 0], 2))
    return ret



class TestInput():
    '''
        states: e.g. ["111", "111", "111"], ["121","222","101"]
        initial_states: e.g., [1, 1, 1], [1, 0, 1]
        node_crash: e.g., -1, 1
    '''
    def __init__(self, states, initial_states, node_crash):
        self.states = states
        self.initial_states = initial_states
        self.node_crash = node_crash

    def __str__(self):
        ret = f"Initial states: {self.initial_states}\n"
        if self.node_crash != -1:
            ret += f"Node [{self.node_crash}] crashed\n"
        ret += f"1st Round states: {self.states}"

        return ret