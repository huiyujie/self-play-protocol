from typing import Dict
import numpy as np
import copy
from Enviroment import EnvManager
from primary_backup.State import State
from util import get_min_pi_softmax, get_min_w, softmax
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
        value_output = []
        policy_output = []
        for i in range(env_mgr.players):
            np_state = np.array(env_mgr.get_states(i)).reshape(1, -1)
            hashed_state = hash_observation(np_state)
            if hashed_state in env_mgr.action_map:
                value, policy = env_mgr.action_map[hashed_state]
            else:
                value, policy = self.model.predict(np_state)
                env_mgr.action_map[hashed_state] = (value, policy)
            value_output.append(value)
            policy_output.append(policy)

        value_output = np.array(value_output)
        policy_output = np.array(policy_output)

        policies = []
        values = []
        for action in actions:
            p = []
            w = []
            for i in range(env_mgr.players):
                if i in env_mgr.get_alive_nodes():
                    p.append(policy_output[i][0][action[i]])
                    w.append(value_output[i][0][action[i]])
                else:
                    p.append(0)
                    w.append(0)
            policies.append(np.array(p))
            values.append(np.array(w))

        return policies, values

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
        sum_n = np.sqrt(parent.parent.n)
        pnw = np.array(
            [
                [get_min_pi_softmax(child.p), child.n, get_min_w(child.w)]
                for child in parent.childs
            ]
        )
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

    def get_policy_train_dnn(self, env_mgr, actions, pis):
        target = np.zeros((env_mgr.players, env_mgr.action_space))
        count = np.zeros((env_mgr.players, env_mgr.action_space))
        for action_set, pi in zip(actions, pis):
            for i in range(env_mgr.players):
                if i in env_mgr.get_alive_nodes():
                    action_value = action_set[i]
                    target[i][action_value] += pi
                    count[i][action_value] += 1

        for i in range(env_mgr.players):
            for j in range(env_mgr.action_space):
                if count[i][j] > 0:
                    target[i][j] /= count[i][j]

        # Apply softmax to pi training target
        for i in range(env_mgr.players):
            target[i] = softmax(target[i])

        return target

    def select_move(self, childs):
        n = np.array([child.n for child in childs])
        log("MCTS: select_move", 1, f"n: {n}")
        pi = n / np.sum(n)
        idx = np.random.choice(np.arange(len(pi), dtype=int), 1, p=pi)[0]
        return idx, pi

    def policy(self, env_mgr: EnvManager, visited_nodes):
        func = "MCTS: policy"
        node = (
            self.sub_root
        )  # Start from CrashNode because the crash state is already determined
        visited_nodes.append(node.parent)  # Track visited MCTSNode during search
        while not env_mgr.is_done():
            # env_mgr.get_current_states()
            if len(node.childs) == 0:
                actions = env_mgr.get_actions()  # get possible actions
                log(func, 2, actions)
                ps, ws = self.compute_mcts_wp(
                    env_mgr, actions
                )  # compute policy and value
                node.childs = [
                    MCTSNode(a, ps[i], env_mgr.players, {})
                    for i, a in enumerate(actions)
                ]
                return node, [0] * env_mgr.players
            # select the child node with the highest UCB value
            ucb = self.get_ucb(node, None, ucb_c=1)
            idx = np.argmax(ucb)
            node = node.childs[idx]  # Get MCTSNode from CrahsNode
            visited_nodes.append(node)
            # _, ws = self.compute_mcts_wp(env_mgr, [node.action])
            env_mgr.step(list(node.action))  # uncertainty is injected here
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

        return node, rewards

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

        # select move
        idx, pi = self.select_move(self.sub_root.childs)
        policy_target = self.get_policy_train_dnn(
            env_mgr, [child.action for child in self.sub_root.childs], pi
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
