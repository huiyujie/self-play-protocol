import concurrent.futures
from collections import defaultdict

from ErrorAgent import parser_error_states
from SelfEnv_2round import SelfEnv_2round, Act
from SelfEnv_2round_4digits import SelfEnv_2round_4digits
from inference import get_all_settings
from mc import inference_all
from utils import construct_bits_string, construct_string_tenary, get_all_combinations, nCr, compute_all_cases

import itertools

def test_construct_bits_string():
    for i in range(32):
        print(construct_bits_string(i, 5))

def test_construct_string_tenary():
    for i in range(27):
        print(construct_string_tenary(i))

def test_SelfEnv_2round_reset():
    env = SelfEnv_2round()
    for i in range(1):
        print(env.reset())

def test_SelfEnv_2round_step():
    env = SelfEnv_2round()
    states = env.reset()
    print(states)
    actions = [0,1,1]
    print(actions)
    next_states, rewards, done, _ = env.step(actions, states)
    print(next_states)
    print(rewards)

def test_Act_Stat_Enum():
    states = [0, 1, 1]
    print(Act.Commit.value in states)
    print(Act.Abort.value in states)

def test_SelfEnv_2round_validate():
    env = SelfEnv_2round()
    states = env.reset()
    actions = [2, 0, 0]
    states = ["101", "101", "101"]
    next_states, rewards, done, _ = env.step(actions, states)
    print(f"Next States: {next_states}, Rewards: {rewards}, done: {done}")

def test_mc_inference_all():
    env = SelfEnv_2round_4digits(players=11)
    Q = None
    inference_all(env, Q)

def test_SelfEnv_2round_4digits_reset():
    env = SelfEnv_2round_4digits(players=5)
    for i in range(10):
        print(env.reset())

def test_get_all_combinations():
    a = [1,3]
    ret = get_all_combinations(a)
    print(ret)

def test_parser_error_states():
    players = 4
    env = SelfEnv_2round_4digits(players=players)
    action_space = players * (2 ** (players-1)) + 1
    for i in range(action_space):
        print(parser_error_states(players, i))
        print(env.reset(i))

def test_dict_pass_by_reference():
    test = {"sum": defaultdict(float), "count": defaultdict(float)}
    test["sum"][0] = 0
    print(test)
    a = modify_dict(test)
    print(a)

def modify_dict(input):
    r = input["sum"]
    r[0] = 2
    return input

def test_get_allsettings():
    for players in range(3, 11, 2):
        settings = get_all_settings(players)
        print(f"players {players}: number of settings: {len(settings)}")

def get_all_setting_size():
    for p in range(3, 17, 2):
        size = (p * 2 ** (p-1) + 1) * 2 ** p
        print(f"players {p}: number of settings: {size}")


def my_operation():
    cnt = 0
    while cnt < 1e6:
        cnt += 1

    return cnt
def test_multithreading():
    executor = concurrent.futures.ProcessPoolExecutor(10)
    futures = [executor.submit(my_operation) for i in range(10)]
    concurrent.futures.wait(futures)
    print(futures[0].result())

def test_tensor_set():
    train_set = set()
    a = [1.0, 1.0, 1.0]
    b = [1.0, 1.0, 1.0]
    train_set.add(str(a))
    train_set.add(str(b))
    print(train_set)


res = compute_all_cases(5)
print(res)