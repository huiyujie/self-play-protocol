
from tf_agents.trajectories import trajectory

from utils import map_idx_to_action, log
from AtomicCommit import reset_envs, step_envs
from tf_agents.policies import py_tf_eager_policy
from tf_agents.trajectories import time_step as ts


def compute_avg_reward(envs, tf_envs, agents, episodes, players):
    this_func = "EVAL"
    failed_case = 0
    policies = [None] * players
    for i in range(players):
        policies[i] = agents[i].policy
    for ep in range(episodes):
        reset_envs(envs, players)
        time_steps = [None] * players
        next_time_steps = [None] * players
        for i in range(players):
            time_steps[i] = tf_envs[i].reset()
        while not time_steps[0].is_last():
            action_steps = [None] * players
            actions = []
            action_indices = []
            # Get action of each agent/env
            for i in range(players):
                action_step = policies[0].action(time_steps[i])
                action_steps[i] = action_step
                act_idx = int(action_step.action)
                action_indices.append(act_idx)
                actions.append(map_idx_to_action(act_idx))
            # actions = [Act.Commit.value, Act.Commit.value, Act.Abort.value]
            for env in envs:
                env.set_action(actions)

            step_envs(envs, actions, players)

            # Go to next state
            for i in range(players):
                next_time_steps[i] = tf_envs[i].step(action_steps[i])

            if any(ts.reward < 0 for ts in next_time_steps):
                print("FAILED")
                failed_case += 1
                for i in range(players):
                    traj = trajectory.from_transition(time_steps[i], action_steps[i], next_time_steps[i])
                    print(traj)
            time_steps = next_time_steps[:]

    print(f"Failed case in total: {failed_case}")
        # print(f"{[ts.reward for ts in time_steps]}")
