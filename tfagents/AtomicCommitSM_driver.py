import random
import time
from collections import defaultdict

from AtomicCommitSM import reset_envs, step_envs
from tf_agents.policies import py_tf_eager_policy
from tf_agents.trajectories import time_step as ts
from tf_agents.trajectories import trajectory

import numpy as np

from utils import log, hash_observation


def collect_data(envs, tf_envs, agent, observer, steps, players):
    this_func = "collect_data"

    num_steps = 0
    # policy = py_tf_eager_policy.PyTFEagerPolicy(agent.collect_policy,
    #                                             use_tf_function=True)
    policies = [None] * players
    for i in range(players):
        policies[i] = py_tf_eager_policy.PyTFEagerPolicy(agent[0].collect_policy, use_tf_function=True)
    while num_steps < steps:

        reset_envs(envs, players)
        time_steps = [None] * players
        next_time_steps = [None] * players
        trajs = [ [1] * 3 for i in range(players)]
        for i in range(players):
            time_steps[i] = envs[i].reset()

        while not time_steps[0].is_last():
            log(this_func, f"{time_steps}")
            action_steps = []
            actions = []
            sa = defaultdict()
            action_dict = defaultdict()
            for i in range(players):
                action_step = policies[0].action(time_steps[i])
                # action_step = action_step.replace(action=np.array(2, dtype=np.int32))
                obs_list = hash_observation(time_steps[i].observation.tolist())

                # have seen same observation with other agents, so they should make same decisions
                if obs_list in sa:
                    actions.append(sa[obs_list])
                    action_steps.append(action_dict[obs_list])
                else:
                    sa[obs_list] = int(action_step.action)
                    action_dict[obs_list] = action_step
                    actions.append(int(action_step.action))
                    action_steps.append(action_step)
                # action_steps.append(action_step)
                # actions.append(int(action_step.action))
            log(this_func, f"action selected: {actions}")
            step_envs(envs, actions, players)

            for i in range(players):
                next_time_steps[i] = envs[i].step(action_steps[i])
                traj = trajectory.from_transition(time_steps[i], action_steps[i], next_time_steps[i])
                trajs[i][time_steps[i].step_type] = traj
                # if np.array_equal(time_steps[i].observation, [1, 1, 1]):
                #     print(traj)
            log(this_func, f"{next_time_steps}")
            time_steps = next_time_steps[:]

        if time_steps[0].step_type == ts.StepType.LAST:
            for i in range(players):
                next_time_steps[i] = envs[i].reset()
                traj = trajectory.from_transition(time_steps[i], action_steps[i], next_time_steps[i])
                trajs[i][time_steps[i].step_type] = traj

        for i in range(players):
            log(this_func, f"#{i} final decision: {envs[i].state_machine.final_decision}")
        for i in range(players):
            # if i in envs[0].crash_nodes: continue
            for traj in trajs[i]:
                log(this_func, f"Store {traj} into buffer {i}")
                observer[0](traj)
        num_steps += 1

def evaluate(envs, tf_envs, policies, episodes, players, logging=False):
    this_func = "EVAL"
    failed_case = 0
    # policy = agent.policy

    for ep in range(episodes):
        reset_envs(envs, players)
        time_steps_trace = [[] for i in range(players)]
        time_steps = [None] * players
        next_time_steps = [None] * players
        for i in range(players):
            time_steps[i] = tf_envs[i].reset()
        while not time_steps[0].is_last():
            log(this_func, f"{time_steps}")
            action_steps = [None] * players
            actions = []
            # Get action of each agent/env
            for i in range(players):
                action_step = policies[0].action(time_steps[i])
                action_steps[i] = action_step
                actions.append(int(action_step.action))
            log(this_func, f"action selected: {actions}")
            step_envs(envs, actions, players)

            # Go to next state
            for i in range(players):
                next_time_steps[i] = tf_envs[i].step(action_steps[i])

            # Keep tracking the ts
            for i in range(players):
                traj = trajectory.from_transition(time_steps[i], action_steps[i], next_time_steps[i])
                time_steps_trace[i].append(f"{time_steps[i].observation} ---> {int(action_steps[i].action)}, reward: {next_time_steps[i].reward}")

            if any(ts.reward < 0 for ts in next_time_steps):
                if logging:
                    print("FAILED")
                    print(f"Initial states: {envs[0].initial_states}")
                    for ts_trace in time_steps_trace:
                        print(ts_trace)
                    for i in range(players):
                        if i in envs[0].crash_nodes: continue
                        print(f"#{i} final decision: {envs[i].state_machine.final_decision}")
                failed_case += 1
                if not logging:
                    for ts_trace in time_steps_trace:
                        print(ts_trace)
                    return failed_case
            time_steps = next_time_steps[:]

        log(this_func, f"crashed nodes: {envs[0].crash_nodes}")

    print(f"Failed case in total: {failed_case}")
    return failed_case