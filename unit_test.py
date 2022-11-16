from SelfEnv_2round import SelfEnv_2round, Act
from SelfEnv_2round_4digits import SelfEnv_2round_4digits
from mc import inference_all
from utils import construct_bits_string, construct_string_tenary, get_all_combinations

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

test_mc_inference_all()