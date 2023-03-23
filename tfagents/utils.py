import argparse
import itertools
import math

from reward import Stat, Act

ENABLE = False
LEVEL = 1

def construct_bits_string(states, n):
    # states: value for string
    # : format
    # 0: use 0 to padding
    # n: length to padding
    # b: binary representation
    s = f'{states:0{n}b}'
    return s

'''
    Fill unneeded digits with 0
    state: input e.g., [1,-1,1]
'''
def pad_input_state(state, players, index):
    fill_value = 0.
    output = []
    for i in range(players):
        if i == index:
            output += state
            output += [float(Stat.Dummy.value)]
        else:
            output += [fill_value] * (players + 1)
    return output

def map_idx_to_action(act_idx):
    if act_idx == 0:
        return float(Act.Abort.value)
    elif act_idx == 1:
        return float(Act.Commit.value)
    elif act_idx == 2:
        return float(Act.DoNothing.value)
    else:
        raise "action index out of range"


def print_digit_information():
    msg = """ 
    Digits for Action:
    4: Abort
    5: Commit
    6: Do nothing
    3: Lost

    Digits in state/message:
    0: no information (fill unneeded positions)
    1: abort
    2：commit
    3: Lost
    """
    print(msg)

def log(func, message):
    if ENABLE:
        print(f"[{func}] {message}")
    else:
        pass

def log_level(level, func, message):
    if level <= LEVEL:
        print(f"[{func}] {message}")
    else:
        pass