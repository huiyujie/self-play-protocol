from tf_agents.environments import tf_py_environment
import sys

from tf_agents.policies import py_tf_eager_policy

sys.path.append("../")
from MultiSM import MultiStateMachine
from checkpoint import restore_policy
from distributed_locking.DistributedLocking import reset_envs, step_envs
from distributed_locking.DistributedLockingEnv import DistributedLockingEnv
from distributed_locking.State import meaning_mapping
from utils import log


## NOT use z3 solver to verify the model for now
def verify(policy, envs, tf_envs, players, protocol, is_log=False):
    this_func = "distributed_locking/eval.py: informal verify"
    if is_log:
        print(f"Verifying {protocol}")
    #TODO: pass existing envs into this function so that we don't need to create new envs
    if envs is None:
        envs = [None] * players
        tf_envs = [None] * players
        multi_sm = MultiStateMachine(players, protocol)
        for i in range(players):
            envs[i] = DistributedLockingEnv(players, i, multi_sm, conf=None)
            tf_envs[i] = tf_py_environment.TFPyEnvironment(envs[i])
    # traverse all possible input space

    for i in range(2**players):
        reset_envs(envs, players, input=i)
        time_steps = [None] * players
        next_time_steps = [None] * players
        for p_idx in range(players):
            time_steps[p_idx] = tf_envs[p_idx].reset()
        if is_log:
            print("----------------")
        while not time_steps[0].is_last():
            log(this_func, f"{time_steps}")
            action_steps = []
            actions = []
            for p_idx in range(players):
                action_step = policy.action(time_steps[p_idx])
                action_steps.append(action_step)
                actions.append(int(action_step.action))
                if is_log:
                    # print(policy.wrapped_policy._q_network(time_steps[p_idx].observation))
                    print(f"{','.join(map(str, time_steps[p_idx].observation.numpy().squeeze()))}:{int(action_step.action)}")
                    # print(f"{list(map(lambda x : meaning_mapping[int(x[1])] if x[0] != 0 else x[1], enumerate(time_steps[p_idx].observation.numpy().squeeze())))} -> "
                    #       f"{meaning_mapping[int(action_step.action)]}")
            log(this_func, f"action selected: {actions}")
            step_envs(envs, actions, players)
            for p_idx in range(players):
                next_time_steps[p_idx] = tf_envs[p_idx].step(action_steps[p_idx])

            time_steps = next_time_steps[:]

        # check final time_steps to check if the model is correct
        if not is_log:
            for ts in time_steps:
                if ts.reward < 0:
                    return False

    return True

if __name__ == "__main__":
    file = f"../chkpt/dl_5p_v{sys.argv[1]}"
    policy = restore_policy(file)
    ret = verify(policy, None, None, 5, "distributed_locking", True)
    print(ret)