"""
This file contains different fixing path for various protocols.
dfs_tracker.load_from_stack_info(version) will be called before training
to load these fixing information into the stack.
"""

two_node_two_round_pb = """
[STACK INFO] Current State Stack (Top -> Bottom):
  - State [1, 2, 2]
    - Unexplored Actions: {0}
    - Explored Actions: set()
    - Fixing Action: 0
  - State [0, 5, 5]
    - Unexplored Actions: {2}
    - Explored Actions: set()
    - Fixing Action: 2
[END OF STACK INFO]
"""

three_node_two_round_pb = """
[STACK INFO] Current State Stack (Top -> Bottom):
  - State [1, 2, 2, 2]
    - Unexplored Actions: {0}
    - Explored Actions: set()
    - Fixing Action: 0
  - State [0, 5, 5, 5]
    - Unexplored Actions: {2}
    - Explored Actions: set()
    - Fixing Action: 2
[END OF STACK INFO]
"""

three_node_three_round_pb = """
[STACK INFO] Current State Stack (Top -> Bottom):
  - State [2, 2, 2, 2]
    - Unexplored Actions: {0}
    - Explored Actions: set()
    - Fixing Action: 0
  - State [1, 2, 2, 2]
    - Unexplored Actions: {2}
    - Explored Actions: set()
    - Fixing Action: 2
  - State [0, 5, 5, 5]
    - Unexplored Actions: {2}
    - Explored Actions: set()
    - Fixing Action: 2
[END OF STACK INFO]
"""

four_node_two_round_pb = """
[STACK INFO] Current State Stack (Top -> Bottom):
  - State [1, 2, 2, 2, 2]
    - Unexplored Actions: {0}
    - Explored Actions: set()
    - Fixing Action: 0
  - State [0, 5, 5, 5, 5]
    - Unexplored Actions: {2}
    - Explored Actions: set()
    - Fixing Action: 2
[END OF STACK INFO]
"""

four_node_three_round_pb = """
[STACK INFO] Current State Stack (Top -> Bottom):
  - State [2, 2, 2, 2, 2]
    - Unexplored Actions: {0}
    - Explored Actions: set()
    - Fixing Action: 0
  - State [1, 2, 2, 2, 2]
    - Unexplored Actions: {2}
    - Explored Actions: set()
    - Fixing Action: 2
  - State [0, 5, 5, 5, 5]
    - Unexplored Actions: {2}
    - Explored Actions: set()
    - Fixing Action: 2
[END OF STACK INFO]
"""

four_node_four_round_pb = """
[STACK INFO] Current State Stack (Top -> Bottom):
  - State [3, 2, 2, 2, 2]
    - Unexplored Actions: {0}
    - Explored Actions: set()
    - Fixing Action: 0
  - State [2, 2, 2, 2, 2]
    - Unexplored Actions: {2}
    - Explored Actions: set()
    - Fixing Action: 2
  - State [1, 2, 2, 2, 2]
    - Unexplored Actions: {2}
    - Explored Actions: set()
    - Fixing Action: 2
  - State [0, 5, 5, 5, 5]
    - Unexplored Actions: {2}
    - Explored Actions: set()
    - Fixing Action: 2
[END OF STACK INFO]
"""

two_node_two_round_ac = """
[STACK INFO] Current State Stack (Top -> Bottom):
  - State [1, 3, 3]
    - Unexplored Actions: {1}
    - Explored Actions: set()
    - Fixing Action: 1
  - State [0, 6, 6]
    - Unexplored Actions: {3}
    - Explored Actions: set()
    - Fixing Action: 3
[END OF STACK INFO]
"""

three_node_two_round_ac = """
[STACK INFO] Current State Stack (Top -> Bottom):
  - State [1, 3, 3, 3]
    - Unexplored Actions: {1}
    - Explored Actions: set()
    - Fixing Action: 1
  - State [0, 6, 6, 6]
    - Unexplored Actions: {3}
    - Explored Actions: set()
    - Fixing Action: 3
[END OF STACK INFO]
"""

three_node_three_round_ac = """
[STACK INFO] Current State Stack (Top -> Bottom):
  - State [2, 3, 3, 3]
    - Unexplored Actions: {1}
    - Explored Actions: set()
    - Fixing Action: 1
  - State [1, 3, 3, 3]
    - Unexplored Actions: {3}
    - Explored Actions: set()
    - Fixing Action: 3
  - State [0, 6, 6, 6]
    - Unexplored Actions: {3}
    - Explored Actions: set()
    - Fixing Action: 3
[END OF STACK INFO]
"""

four_node_two_round_ac = """
[STACK INFO] Current State Stack (Top -> Bottom):
  - State [1, 3, 3, 3, 3]
    - Unexplored Actions: {1}
    - Explored Actions: set()
    - Fixing Action: 1
  - State [0, 6, 6, 6, 6]
    - Unexplored Actions: {3}
    - Explored Actions: set()
    - Fixing Action: 3
[END OF STACK INFO]
"""

four_node_three_round_ac = """
[STACK INFO] Current State Stack (Top -> Bottom):
  - State [2, 3, 3, 3, 3]
    - Unexplored Actions: {1}
    - Explored Actions: set()
    - Fixing Action: 1
  - State [1, 3, 3, 3, 3]
    - Unexplored Actions: {3}
    - Explored Actions: set()
    - Fixing Action: 3
  - State [0, 6, 6, 6, 6]
    - Unexplored Actions: {3}
    - Explored Actions: set()
    - Fixing Action: 3
[END OF STACK INFO]
"""

four_node_four_round_ac = """
[STACK INFO] Current State Stack (Top -> Bottom):
  - State [3, 3, 3, 3, 3]
    - Unexplored Actions: {1}
    - Explored Actions: set()
    - Fixing Action: 1
  - State [2, 3, 3, 3, 3]
    - Unexplored Actions: {3}
    - Explored Actions: set()
    - Fixing Action: 3
  - State [1, 3, 3, 3, 3]
    - Unexplored Actions: {3}
    - Explored Actions: set()
    - Fixing Action: 3
  - State [0, 6, 6, 6, 6]
    - Unexplored Actions: {3}
    - Explored Actions: set()
    - Fixing Action: 3
[END OF STACK INFO]
"""

FIX_INFOS = {
    ("primary_backup", 2, 2): two_node_two_round_pb,
    ("primary_backup", 3, 2): three_node_two_round_pb,
    ("primary_backup", 3, 3): three_node_three_round_pb,
    ("primary_backup", 4, 2): four_node_two_round_pb,
    ("primary_backup", 4, 3): four_node_three_round_pb,
    ("primary_backup", 4, 4): four_node_four_round_pb,
    ("atomic_commit", 2, 2): two_node_two_round_ac,
    ("atomic_commit", 3, 2): three_node_two_round_ac,
    ("atomic_commit", 3, 3): three_node_three_round_ac,
    ("atomic_commit", 4, 2): four_node_two_round_ac,
    ("atomic_commit", 4, 3): four_node_three_round_ac,
    ("atomic_commit", 4, 4): four_node_four_round_ac,
}


def get_fix_info(protocol: str, num_nodes: int, num_round: int) -> str:
    key = (protocol, num_nodes, num_round)
    if key not in FIX_INFOS:
        raise ValueError(f"Invalid protocol '{protocol}' or node count '{num_nodes}'.")
    return FIX_INFOS[key]
