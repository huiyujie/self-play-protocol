import argparse
import itertools

def parse_arg():
    parser = argparse.ArgumentParser()
    parser.add_argument("--iter", type=int, help="playing iteration", required=True)
    parser.add_argument("--players", type=int, help="number of players", required=True)
    parser.add_argument("--epsilon_decay_rate", type=int, help="epsilon decay 0.1 every iterations", default=1e4)
    parser.add_argument("--epsilon", type=float, help="epsilon", default=0.5)
    parser.add_argument("--train_size_limit", type=int, help="limit the training size", default=0)

    opt = parser.parse_args()
    return opt


def construct_bits_string(states, n):
    # states: value for string
    # : format
    # 0: use 0 to padding
    # n: length to padding
    # b: binary representation
    s = f'{states:0{n}b}'
    return s

def ternary (n):
    if n == 0:
        return '0'
    nums = []
    while n:
        n, r = divmod(n, 3)
        nums.append(str(r))
    return ''.join(reversed(nums))

def construct_string_tenary(i):
    temp = ternary(i)
    while len(temp) < 3:
        temp = '0' + temp
    return temp


def get_all_combinations(nodes):
    ret = []
    l = len(nodes)
    for i in range(l+1):
        for subset in itertools.combinations(nodes, i):
            ret.append(subset)

    return ret

def print_digit_information():
    msg = """ 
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
    """
    print(msg)
