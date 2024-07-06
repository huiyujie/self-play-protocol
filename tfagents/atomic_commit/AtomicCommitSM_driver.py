import random
import time
from collections import defaultdict

from .AtomicCommitSM import reset_envs, step_envs
from tf_agents.policies import py_tf_eager_policy
from tf_agents.trajectories import time_step as ts
from tf_agents.trajectories import trajectory

import numpy as np

from utils import log, hash_observation
from atomic_commit.State import State

def collect_data(envs, agent, observer, steps, players, is_refine, failed_cases):
    this_func = "collect_data"
    num_steps = 0



    # policy = py_tf_eager_policy.PyTFEagerPolicy(agent.collect_policy,
    #                                             use_tf_function=True)




    policies = [None] * players
    for i in range(players):
        policies[i] = py_tf_eager_policy.PyTFEagerPolicy(agent[0].collect_policy, use_tf_function=True)

    while num_steps < steps:
        # print(num_steps)
        if is_refine:
            if num_steps < steps / 2:
                setting = random.choice(failed_cases)
                log(this_func, "crash setting: " + str(setting))
            else:
                setting = None


        # Changed
        reset_envs(envs, players,  input=setting if is_refine else None)

        time_steps = [None] * players
        next_time_steps = [None] * players
        trajs = [ [1] * 2 for i in range(players)]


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
                if i in envs[0].crash_nodes:
                    # assume crash nodes' action is Lost(4)
                    actions.append(int(State.Dummy.value))
                    # dummy information
                    new_action_step = action_step.replace(action=np.array(int(State.Dummy.value),
                                                                          dtype=np.int32))
                    action_steps.append(new_action_step)
                    continue

                # All states will do abort
                # actions.append(int(State.Abort.value))
                # new_action_step = action_step.replace(action=np.array(1, dtype=np.int32))
                # action_steps.append(new_action_step)
                # continue

                # if envs[i].current_round == 1:
                #     # assume the first round is always Do nothing(2)
                #     actions.append(int(State.DoNothingCommit.value))
                #     new_action_step = action_step.replace(action=np.array(2, dtype=np.int32))
                #     action_steps.append(new_action_step)
                #     continue

                # Optinal: if the input is all local commits, then force to Commit
                if np.all(time_steps[i].observation == int(State.LocalCommit.value)):
                    actions.append(int(State.Commit.value))
                    new_action_step = action_step.replace(action=np.array(int(State.Commit.value)-1,
                                                                          dtype=np.int32))
                    action_steps.append(new_action_step)
                    continue

                obs_list = hash_observation(time_steps[i].observation.tolist())
                # if np.equal(time_steps[i].observation, [2, 2, 4]).all():
                #     actions.append(int(State.DoNothingCommit.value))
                #     new_action_step = action_step.replace(action=np.array(2, dtype=np.int32))
                #     action_steps.append(new_action_step)
                #     continue
                # if np.equal(time_steps[i].observation, [2, 4, 2]).all():
                #     actions.append(int(State.DoNothingCommit.value))
                #     new_action_step = action_step.replace(action=np.array(2, dtype=np.int32))
                #     action_steps.append(new_action_step)
                #     continue
                # have seen same observation with other agents, so they should make same decisions
                if obs_list in sa:
                    actions.append(sa[obs_list])
                    action_steps.append(action_dict[obs_list])
                else:
                    sa[obs_list] = int(action_step.action) + 1 # +1 because the action space is [0, 2]
                    action_dict[obs_list] = action_step
                    actions.append(int(action_step.action) + 1) # +1 because the action space is [0, 2]
                    action_steps.append(action_step)
                # action_steps.append(action_step)
                # actions.append(int(action_step.action))
            log(this_func, f"action selected: {actions}")
            # changed
            # step_envs(envs, actions, players)
            step_envs(envs, actions, players, input=setting if is_refine else None)

            for i in range(players):
                next_time_steps[i] = envs[i].step(action_steps[i])

                traj = trajectory.from_transition(time_steps[i], action_steps[i], next_time_steps[i])
                trajs[i][time_steps[i].step_type] = traj
            time_steps = next_time_steps[:]

        # # The Reason to do this is to make sure when fething data from dataset, the last step observation doesn't
        # # connect to the first step observation of next episode
        # if time_steps[0].step_type == ts.StepType.LAST:
        #     for i in range(players):
        #         next_time_steps[i] = envs[i].reset()
        #         traj = trajectory.from_transition(time_steps[i], action_steps[i], next_time_steps[i])
        #         trajs[i][time_steps[i].step_type] = traj

        for i in range(players):
            log(this_func, f"#{i} final decision: {envs[i].state_machine.final_decision}")
        for i in range(players):
            # For those nodes that make decision at 1st round but crash at 2nd round
            # Should also consider them
            if i in envs[0].crash_nodes:
                if envs[i].state_machine.final_decision is not None and envs[i].is_conflict:
                    trajs[i][0] = trajs[i][0].replace(reward=np.array(trajs[i][1].reward * 0.5, dtype=np.float32))
                    if not np.all(time_steps[i].observation == int(State.LocalCommit.value)):
                        log(this_func, f"Store {trajs[i][0]} into buffer 0")
                        observer[0](trajs[i][0])
                continue
            trajs[i][0] = trajs[i][0].replace(reward=np.array(trajs[i][1].reward * 0.5, dtype=np.float32))
            trajs[i][1] = trajs[i][1].replace(reward=np.array(trajs[i][1].reward * 0.5, dtype=np.float32))
            # for traj in trajs[i]:
            #     if not np.all(traj.observation == int(State.LocalCommit.value)):
            #         log(this_func, f"Store {traj} into buffer 0")
            #         if isinstance(traj.reward, np.ndarray) & traj.reward.size != 1:
            #             # print("Here I change the reward")
            #             # print(traj)
            #             old_traj = traj
            #
            #             new_traj = trajectory.Trajectory(
            #                 step_type=old_traj.step_type,
            #                 observation=old_traj.observation,
            #                 action=old_traj.action,
            #                 policy_info=old_traj.policy_info,
            #                 next_step_type=old_traj.next_step_type,
            #                 reward=np.array(traj.reward[0], dtype=np.float32),
            #                 discount=old_traj.discount
            #             )
            #             observer[0](new_traj)
            #
            #         else:
            #             observer[0](traj)
            for traj in trajs[i]:
                if not np.all(traj.observation == int(State.LocalCommit.value)):
                    log(this_func, f"Store {traj} into buffer 0")
                    observer[0](traj)
        num_steps += 1

def evaluate(envs, tf_envs, policies, episodes, players, logging=False):
    this_func = "EVAL"
    failed_case = 0
    # policy = agent.policy
    # policies[0] = py_tf_eager_policy.PyTFEagerPolicy(policies[0], use_tf_function=True)
    for ep in range(episodes):
        reset_envs(envs, players)
        time_steps_trace = [[] for i in range(players)]
        time_steps = [None] * players
        next_time_steps = [None] * players
        for i in range(players):
            time_steps[i] = tf_envs[i].reset()
        while not time_steps[0].is_last():
            log(this_func, f"{time_steps}")
            action_steps = []
            actions = []
            # Get action of each agent/env
            for i in range(players):
                action_step = policies[0].action(time_steps[i])
                if i in envs[0].crash_nodes:
                    actions.append(int(State.Dummy.value))
                    action_steps.append(action_step)
                    continue
                if np.all(time_steps[i].observation == int(State.LocalCommit.value)):
                    actions.append(int(State.Commit.value))
                    # new_action_step = action_step.replace(action=np.array(0, dtype=np.int32))
                    action_steps.append(action_step)
                    continue
                actions.append(int(action_step.action) + 1) # +1 because the action space is [0, 2]
                action_steps.append(action_step)
            log(this_func, f"action selected: {actions}")
            step_envs(envs, actions, players)

            # Go to next state
            for i in range(players):
                next_time_steps[i] = tf_envs[i].step(action_steps[i])

            # Keep tracking the ts
            for i in range(players):
                traj = trajectory.from_transition(time_steps[i], action_steps[i], next_time_steps[i])
                time_steps_trace[i].append(f"{time_steps[i].observation} ---> {actions[i]}, reward: {next_time_steps[i].reward}")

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

def states_exist(states, obs):
    condition = [np.all(obs == value) for value in states]
    return np.logical_or.reduce(condition)