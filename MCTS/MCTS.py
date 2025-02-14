from typing import Dict
import numpy as np
import copy
from Enviroment import EnvManager
from primary_backup.State import State
from util import get_min, masked_softmax, softmax
from utils import hash_observation, log


class MCTSNode:
    """
    Represent one node in Monte Carlo Tree.
    Each MCTSNode has its unique representation.
    In our case, it is the observed states of all nodes even one node cannot know other nodes state during inference
    """

    def __init__(self, action, p, players, crashed_nodes_map: Dict[tuple, "CrashNode"]):
        self.n = 0  # visit count
        self.p = p  # prior probablity (predicted by NN)
        self.w = np.array([0.0] * players)  # accumulated win value
        self.action = action  # action taken at this Node
        self.crashed_nodes_map = crashed_nodes_map  # Track crashed nodes

    def __str__(self):
        ret = f"action: {self.action}, n: {self.n}, p: {self.p}, w: {self.w}"
        return ret


class CrashNode:
    """
    Insert between 2 MCTSNode to track crashed nodes
    """

    def __init__(self, parent: MCTSNode, crash_key: tuple):
        self.crash_key = crash_key
        self.parent = parent
        self.childs: list[MCTSNode] = []  # should be the same as parent.childs

    def __str__(self):
        ret = f"crashed nodes: {self.crash_key}"
        return ret


class MCTS:
    """
    Implement Monte Carlo Tree Search
    """

    def __init__(self, model, players, init_crash_nodes):
        key = tuple(init_crash_nodes)
        self.root = MCTSNode(None, 0, players, {})
        self.root.crashed_nodes_map[key] = CrashNode(self.root, key)
        self.sub_root = self.root.crashed_nodes_map[key]
        self.model = model

    def compute_mcts_wp(self, env_mgr, actions):
        """
        actions: [[a1, a2, a3, ...], [], [], ...]
        values: win/q value of each action based current state of each env
        calculated action values by taking average of all states
        policies: action distribution based on current state of each env
        """
        policy_output = []
        for i in range(env_mgr.players):
            policy = self.model.predict_policy(env_mgr.get_states(i))
            policy = np.squeeze(policy)
            softmaxed_policy = softmax(policy)
            policy_output.append(softmaxed_policy)

        policy_output = np.array(policy_output)

        policies = []
        for action in actions:
            p = []
            for i in range(env_mgr.players):
                if i in env_mgr.get_alive_nodes():
                    p.append(policy_output[i][action[i]])
                else:
                    p.append(0)

            policies.append(np.array(p))
        return policies

    # Update Q value and visit count of all visited nodes
    def backprop(self, visited_nodes, rewards, players):
        for node in visited_nodes:
            node.n += 1
            if node.action is None:  # The root node
                continue
            for i in range(players):
                if node.action[i] != State.Lost.value:
                    node.w[i] += rewards[i]

    def get_ucb(self, parent: CrashNode, dirichlet_noise, ucb_c):
        # sum_n = np.sqrt(parent.parent.n)
        pnw = np.array(
            [[get_min(child.p), child.n, get_min(child.w)] for child in parent.childs]
        )
        sum_n = np.sqrt(np.sum(pnw[:, 1]))
        p = pnw[:, 0]  # priors
        n = pnw[:, 1]  # visit count
        w = pnw[:, 2]  # accumulated win
        if dirichlet_noise is not None:  # add noise for root's priors
            p = 0.75 * p + 0.25 * dirichlet_noise
        q = w / (
            n + np.finfo(np.float32).eps
        )  # value based on win values (exploitation)
        u = p * (sum_n / (1 + n))  # value based on prior * visit count (exploration)

        val = q + u * ucb_c  # exploitation + exploration
        return val

    # Get policy target for training policy network
    # Calculated by summing up all visited count of each action and normalize it
    # Return: [s1:[p1, p2, p3, ...], s2:[], [], ...]
    def get_policy_train_dnn(self, env_mgr, actions, pis):
        target = np.zeros((env_mgr.players, env_mgr.action_space))
        for action_set, pi in zip(actions, pis):
            for i in range(env_mgr.players):
                if i in env_mgr.get_alive_nodes():
                    action_value = action_set[i]
                    target[i][action_value] += pi
        row_sums = np.sum(target, axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1
        target = target / row_sums
        return target

    def select_move(self, childs, is_inference=False):
        n = np.array([child.n for child in childs])
        log("MCTS: select_move", 1, f"n: {n}")
        pi = n / np.sum(n)
        if is_inference:
            idx = np.argmax(pi)
        else:
            idx = np.random.choice(np.arange(len(pi), dtype=int), 1, p=pi)[0]
        return idx, n

    def policy(self, env_mgr: EnvManager, visited_nodes, setting=None):
        func = "MCTS: policy"
        node = (
            self.sub_root
        )  # Start from CrashNode because the crash state is already determined
        visited_nodes.append(node.parent)  # Track visited MCTSNode during search
        while not env_mgr.is_done():
            # env_mgr.get_current_states()
            if len(node.childs) == 0:
                freeze_idx, freeze_action = [], 0
                actions = env_mgr.get_actions(
                    env_mgr.get_zero_based_round(), freeze_idx, freeze_action
                )  # get possible actions
                actions = self.filter_action(env_mgr, actions)
                log(func, 2, actions)
                ps = self.compute_mcts_wp(env_mgr, actions)  # compute policy and value
                node.childs = [
                    MCTSNode(a, ps[i], env_mgr.players, {})
                    for i, a in enumerate(actions)
                ]
                return node, [0] * env_mgr.players
            # select the child node with the highest UCB value
            ucb = self.get_ucb(node, None, ucb_c=2)
            idx = np.argmax(ucb)
            node = node.childs[idx]  # Get MCTSNode from CrahsNode
            visited_nodes.append(node)
            # _, ws = self.compute_mcts_wp(env_mgr, [node.action])
            env_mgr.step(list(node.action), setting)  # uncertainty is injected here
            # We don't need to insert another crashnode
            if env_mgr.is_done():
                break
            key = tuple(env_mgr.get_crash_nodes())
            if key in node.crashed_nodes_map:
                node = node.crashed_nodes_map[key]
            else:
                crash_node = CrashNode(node, key)
                node.crashed_nodes_map[key] = crash_node
                node = crash_node

        rewards = env_mgr.get_rewards()
        # if all(r >= 0 for r in rewards):
        #     rewards = self.update_universal_rewards(env_mgr, rewards, node.action)
        return node, rewards

    # Filter action set by checking those fixed actions
    def filter_action(self, env_mgr, actions):
        filtered_action = []
        simulated_actions = []  # action that is already simulated that should be fixed
        for i in range(env_mgr.players):
            if i in env_mgr.get_alive_nodes():
                simulated_actions.append(
                    self.get_simulation_result(env_mgr.get_states(i))
                )  # can be None if hasn't been simulated before
            else:
                simulated_actions.append(State.Lost.value)
        for action in actions:
            ok_to_add = True
            for i in range(env_mgr.players):
                if simulated_actions[i] is None:
                    continue
                else:
                    if action[i] != simulated_actions[i]:
                        ok_to_add = False
                        break
            if ok_to_add:
                filtered_action.append(action)
        return filtered_action

    def get_simulation_result(self, state):
        return self.model.get_simulation_result(state)

    def set_simulation_result(self, state, action):
        succeed = self.model.set_simulation_result(state, action)
        if not succeed:
            print(
                f"Failed to set simulation result for state {state} to action {action}, value already set as {self.model.get_simulation_result(state)}"
            )
        else:
            print(f"Set simulation result for state {state} to action {action}")
        return succeed
    
    def reset_simulation_result(self, state):
        self.model.set_simulation_result(state, None)
        print(f"Reset simulation result for state {state}")

    # Update simulation results of policy model to fix some actions
    def update_simulation_result(self, env_mgr, policy_target):
        for i in range(env_mgr.players):
            if i in env_mgr.get_alive_nodes():
                for j in range(env_mgr.action_space):
                    if policy_target[i][j] >= 0.5:
                        succeed = self.model.set_simulation_result(
                            env_mgr.get_states(i), j
                        )
                        if succeed:
                            print(
                                f"Update simulation result for state {env_mgr.get_states(i)} to action {j}"
                            )
                        break

    # Check whether pattern is matched like 332 + 334 or 333 + 334
    def check_msg(self, env_mgr):
        if len(env_mgr.get_crash_nodes()) == 1:
            first_msg = env_mgr.get_received_msg(env_mgr.get_alive_nodes()[0])
            receive_same = all(
                env_mgr.get_received_msg(i) == first_msg
                for i in env_mgr.get_alive_nodes()
            )
            if not receive_same:
                # Find the node that has received Lost and get the index of Lost
                for i in env_mgr.get_alive_nodes():
                    indicies = [
                        j
                        for j, x in enumerate(env_mgr.get_received_msg(i))
                        if x == State.Lost.value
                    ]
                    if len(indicies) >= 1:
                        node_with_lost = i
                        break
                # Node node_with_lost has received Lost from indicies[0]
                # Trying to find opposite msg that we want to check later
                # Then need to find current state of the node that hasn't received Lost
                for i in env_mgr.get_alive_nodes():
                    if i != node_with_lost:
                        opposite_msg = env_mgr.get_states(i)
                        opposite_msg[indicies[0] * 2] = (
                            State.DoNothing_Zero.value
                            if opposite_msg[indicies[0] * 2]
                            == State.DoNothing_One.value
                            else State.DoNothing_One.value
                        )
                        break
                return True, opposite_msg
            else:
                return False, None
        else:
            return False, None

    def update_universal_rewards(self, env_mgr, rewards, action_set):
        match, state_to_check = self.check_msg(env_mgr)
        if match:
            values = self.model.predict_all_values(state_to_check, env_mgr.action_space)
            other_action = np.argmax(np.array(values))
            for i in env_mgr.get_alive_nodes():
                # check conflict, if conflict, update reward
                if action_set[i] != other_action:
                    rewards[i] = -1
        return rewards

    def execute(self, env_mgr, iterations):
        func = "MCTS: execute"
        for i in range(iterations):
            log(func, 2, f"####Iteration {i}#####")
            policy_nodes = []  # visited node during current iteration
            cenv_mgr = copy.deepcopy(
                env_mgr
            )  # copy env_mgr to avoid changing the original one
            _, rewards = self.policy(cenv_mgr, policy_nodes)
            self.backprop(policy_nodes, rewards, env_mgr.players)

            for node in policy_nodes:
                log(func, 2, node)

        # select move, and return visited counts of all child nodes
        idx, ns = self.select_move(self.sub_root.childs)
        policy_target = self.get_policy_train_dnn(
            env_mgr, [child.action for child in self.sub_root.childs], ns
        )

        return self.sub_root.childs[idx].action, policy_target

    def update_tree(self, env_mgr, action):
        # Get MCTSNode based on action
        if len(self.sub_root.childs) == 0:
            log("MCTS: update_tree", 1, "Action not found in tree, expand the tree")
            self.sub_root.childs = [MCTSNode(action, 1, env_mgr.players, {})]
            self.sub_root = self.sub_root.childs[0]
        else:
            for child in self.sub_root.childs:
                if child.action == action:
                    log("MCTS: update_tree", 1, "Action found in tree")
                    self.sub_root = child

        key = tuple(env_mgr.get_crash_nodes())
        if key in self.sub_root.crashed_nodes_map:
            log("MCTS: update_tree", 1, "Find next CrashNode")
            self.sub_root = self.sub_root.crashed_nodes_map[key]
            return
        else:
            log("MCTS: update_tree", 1, "Create new CrashNode")
            crash_node = CrashNode(self.sub_root, key)
            self.sub_root.crashed_nodes_map[key] = crash_node
            self.sub_root = crash_node
            return
        log("MCTS: update_tree", "Something wrong")
        exit(-1)

    def visualize_tree(self, root, level=0):
        if isinstance(root, MCTSNode):
            if root.n > 0:
                print("\t" * level, root)
            for crash_child in root.crashed_nodes_map.values():
                self.visualize_tree(crash_child, level + 1)
        elif isinstance(root, CrashNode):
            print("\t" * level, root)
            for child in root.childs:
                self.visualize_tree(child, level + 1)

    def check_list(self, lst, state_value):
        # filter out LocalOne (6) or LocalZero (5) first
        filtered_lsit = [item for item in lst if item != state_value]
        # All LocalOne case is fine
        # if len(filtered_lsit) == 0:
        #     return False
        # Filter out cases that only consists of Lost (4) and LocalOne (6) or LocalZero (5)
        return all(item == State.Lost.value for item in filtered_lsit)

    def get_filter_idx_backup(self, env_mgr):
        idx_to_restrict = []
        freeze_action = None
        for i in range(env_mgr.players):
            if i not in env_mgr.get_alive_nodes():
                continue
            msg = env_mgr.get_received_msg(i)
            # Check {LocalZero, Lost} or {LocalOne, Lost} at the same time. These 2 scenarios cannot happen at the same time
            if State.LocalOne.value in msg and self.check_list(
                msg, State.LocalOne.value
            ):
                idx_to_restrict.append(i)
                freeze_action = State.DoNothing_One.value
            if State.LocalZero.value in msg and self.check_list(
                msg, State.LocalZero.value
            ):
                idx_to_restrict.append(i)
                freeze_action = State.DoNothing_Zero.value
        return idx_to_restrict, freeze_action

    def check_list_backup(self, lst):
        if State.LocalOne.value in lst and State.LocalZero.value in lst:
            return True
        return False

    def get_filter_idx(self, env_mgr):
        idx_to_restrict = []
        for i in range(env_mgr.players):
            if i not in env_mgr.get_alive_nodes():
                continue
            msg = env_mgr.get_received_msg(i)
            if self.check_list(msg, State.LocalZero.value):
                idx_to_restrict.append(i)
        return idx_to_restrict, State.Zero.value
