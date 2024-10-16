import sys

import numpy as np
import pandas as pd



def parse_file(filename, state):
    with open(filename, 'r') as f:
        lines = f.readlines()
    for i, line in enumerate(lines):
        if line.startswith("COLLECT ITER"):
            print(line)
        if line.startswith(f'E([{state}]'):
            print(lines[i-1])
            print(lines[i])
            print(lines[i+1])
        if line.startswith("Current E"):
            print(line)

def get_selection(filename, iter, states):
    with open(filename, 'r') as f:
        lines = f.readlines()
    for i, line in enumerate(lines):
        if line.startswith(f'COLLECT ITERATION'):
            print(line)
            idx = i
            cnt = len(states)
            while cnt > 0:
                for s in states:
                    if s in lines[idx]:
                        cnt -= 1
                        print(lines[idx])
                idx -= 1


def get_allstates_to_action(filename, action):
    with open(filename, 'r') as f:
        lines = f.readlines()
    for i, line in enumerate(lines):
        if line.startswith(f"COLLECT ITERATION"):
            print(line)
            idx = i
            while not lines[idx].startswith("EVALUATING"):
                if f"-> {action}" in lines[idx]:
                    print(lines[idx])
                idx -= 1

if __name__ == "__main__":
    parse_file(f"logs/dl_5p_v{sys.argv[1]}.log", sys.argv[2])
    # get_selection("logs/dqn_3p_v6.14.log", 500, ["5, 5, 3", "5, 5, 5", "5, 5, 6", "2, 2, 4", "6, 6, 3"])
    # get_allstates_to_action("logs/dqn_3p_v6.14.log", 1)