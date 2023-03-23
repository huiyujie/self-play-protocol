
from tf_agents.trajectories import trajectory

from utils import map_idx_to_action, log
from AtomicCommit import reset_envs, step_envs
from tf_agents.policies import py_tf_eager_policy
from tf_agents.trajectories import time_step as ts

def collect_data(envs, tf_envs, agents, observers, steps, players):
    this_func = "collect_data"
    num_steps = 0
    policies = [None] * players
    for i in range(players):
        policies[i] = py_tf_eager_policy.PyTFEagerPolicy(agents[i].collect_policy,
                                                         use_tf_function=True)

    while num_steps < steps:
        reset_envs(envs, players)
        time_steps = [None] * players
        next_time_steps = [None] * players
        trajs = [ [None] * 3 for i in range(players)]
        for i in range(players):
            time_steps[i] = envs[i].reset()
        while not time_steps[0].is_last():
            log(this_func, f"{time_steps}")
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

            log(this_func, f"{actions}")
            step_envs(envs, actions, players)

            # Go to next state
            for i in range(players):
                next_time_steps[i] = envs[i].step(action_steps[i])
                traj = trajectory.from_transition(time_steps[i], action_steps[i], next_time_steps[i])
                trajs[i][time_steps[i].step_type] = traj
            time_steps = next_time_steps[:]

            '''
            ###IMPORTANT###:
            Need traj transition from LAST to FIRST of next episodes
            For one episode, stores 3 trajs in buffer, which are:
                [1,2,1,0,.....]
                [1,2,1,4,.....]
                [0,0,0,0,.....]
            When training, dataset will fetch 2 consecutive trajs at one time,
            so for one episodes, it will fetch 2 training data.
            '''
            if time_steps[0].step_type == ts.StepType.LAST:
                for i in range(players):
                    next_time_steps[i] = envs[i].reset()
                    traj = trajectory.from_transition(time_steps[i], action_steps[i], next_time_steps[i])
                    trajs[i][time_steps[i].step_type] = traj

        log(this_func, f"{trajs}")
        for i in range(players):
            if i in envs[0].crash_nodes: continue
            for traj in trajs[i]:
                observers[0](traj)
        num_steps += 1