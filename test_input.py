from reward import Stat


def create_test_inputs_3players():
    ret = []
    ret.append(TestInput(["111", "111", "111"], [1, 1, 1], -1))
    ret.append(TestInput(["111(x)", "111", "111"], [1, 1, 1], 0))
    ret.append(TestInput(["111", "111(x)", "1x1"], [1, 1, 1], 1))
    ret.append(TestInput(["1x1", "111(x)", "1x1"], [1, 1, 1], 1))
    ret.append(TestInput(["1x1", "101(x)", "1x1"], [1, 0, 1], 1))
    ret.append(TestInput(["1x1", "101(x)", "101"], [1, 0, 1], 1))
    ret.append(TestInput(["110", "11x", "110(x)"], [1, 1, 0], 2))
    return ret

def create_test_inputs_5players():
    ret = []
    ret.append(TestInput(["11111", "11111", "11111", "11111", "11111"], [1, 1, 1, 1, 1], -1))
    ret.append(TestInput(["11111(x)", "11111", "11111", "11111", "11111"], [1, 1, 1, 1, 1], 0))
    ret.append(TestInput(["11111", "11111(x)", "1x111", "1x111", "1x111"], [1, 1, 1, 1, 1], 1))
    ret.append(TestInput(["1x111", "11111(x)", "1x111", "1x111", "1x111"], [1, 1, 1, 1, 1], 1))
    ret.append(TestInput(["1x111", "10111(x)", "1x111", "1x111", "1x111"], [1, 0, 1, 1, 1], 1))
    ret.append(TestInput(["1x111", "10111(x)", "10111", "10111", "10111"], [1, 0, 1, 1, 1], 1))
    ret.append(TestInput(["11011", "11x11", "11011(x)", "11x11", "11x11"], [1, 1, 0, 1, 1], 2))
    return ret

def create_test_input_7players():
    pass



class TestInput():
    '''
        states: e.g. ["111", "111", "111"], ["1x1","101(x)","101"]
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

def create_test_inputs_3playersNN():
    ret = []
    l = float(Stat.Lost.value)
    ret.append(TestInputNN([[-1., -1., -1.], [-1., -1., -1.], [-1., -1., -1.]], [-1., -1., -1.], -1))
    ret.append(TestInputNN([[-1., -1., 1.], [-1., -1., 1.], [-1., -1., 1.]], [-1., -1., 1.], -1))
    ret.append(TestInputNN([[-1., 1., -1.], [-1., 1., -1.], [-1., 1., -1.]], [-1., 1., -1.], -1))
    ret.append(TestInputNN([[-1., 1., 1.], [-1., 1., 1.], [-1., 1., 1.]], [-1., 1., 1.], -1))
    ret.append(TestInputNN([[1., -1., -1.], [1., -1., -1.], [1., -1., -1.]], [1., -1., -1.], -1))
    ret.append(TestInputNN([[1., -1., 1.], [1., -1., 1.], [1., -1., 1.]], [1., -1., 1.], -1))
    ret.append(TestInputNN([[1., 1., -1.], [1., 1., -1.], [1., 1., -1.]], [1., 1., -1.], -1))
    ret.append(TestInputNN([[1., 1., 1.], [1., 1., 1.], [1., 1., 1.]], [1., 1., 1.], -1))
    ret.append(TestInputNN([[-1., 1., -1.], [l, 1., -1.], [l, 1., -1.]], [-1., 1., -1.], 0))
    ret.append(TestInputNN([[-1., 1., -1.], [-1., 1., -1.], [l, 1., -1.]], [-1., 1., -1.], 0))
    ret.append(TestInputNN([[-1., 1., -1.], [l, 1., -1.], [-1., 1., -1.]], [-1., 1., -1.], 0))
    ret.append(TestInputNN([[-1., 1., 1.], [l, 1., 1.], [l, 1., 1.]], [-1., 1., 1.], 0))
    ret.append(TestInputNN([[1., 1., 1.], [1., 1., 1.], [1., l, 1.]], [1., 1., 1.], 1))
    ret.append(TestInputNN([[1., l, 1.], [1., 1., 1.], [1., l, 1.]], [1., 1., 1.], 1))
    ret.append(TestInputNN([[1., l, 1.], [1., -1., 1.], [1., l, 1.]], [1., -1., 1.], 1))
    ret.append(TestInputNN([[1., l, 1.], [1., -1., 1.], [1., -1., 1.]], [1., -1., 1.], 1))
    ret.append(TestInputNN([[-1., -1., 1.], [-1., -1., l], [1., -1., 1.]], [1., -1., 1.], 2))





    # ret.append(TestInputNN([[-1., 1., 1.], [-1., 1., 1.], [-1., 1., 1.]], [-1., 1., 1.], 0))
    # ret.append(TestInputNN([[-1., 1., 1.], [l, 1., 1.], [l, 1., 1.]], [-1., 1., 1.], 0))
    return ret


class TestInputNN():
    def __init__(self, states, initial_states, node_crash):
        self.states = states
        self.initial_states = initial_states
        self.node_crash = node_crash
