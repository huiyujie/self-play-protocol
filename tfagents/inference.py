from tf_agents.environments import tf_py_environment

from AtomicCommitSMEnv import AtomicCommitSMEnv
from MultiSM import MultiStateMachine
from checkpoint import restore_policy
from AtomicCommitSM_driver import evaluate
from utils import parse_arg

if __name__ == "__main__":
    opt = parse_arg()
    print(opt)
    players = opt.players
    envs = [None] * players
    tf_envs = [None] * players

    multi_sm = MultiStateMachine(players)
    for i in range(players):
        envs[i] = AtomicCommitSMEnv(players, i, multi_sm)
        tf_envs[i] = tf_py_environment.TFPyEnvironment(envs[i])


    if opt.load_dir:
        print(f"LOAD policy from {opt.load_dir}")
        policy = restore_policy(opt.load_dir)
    else:
        print("ERROR! no load dir provided")
        exit()

    evaluate(envs, tf_envs, [policy], 1000, players, logging=True)
