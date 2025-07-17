
import numpy as np
from generate_combs import CrashInfo, Info


def create_info_manually() -> Info:
    initial_value = 15
    num_rounds = 4
    info = Info(initial_value, num_rounds)

    # Common alive set before crashes
    all_nodes = [0, 1, 2, 3]

    # Rounds 0-2: no crashes, all nodes alive, empty receive
    for round_num in range(3):
        crash = []
        alive = all_nodes
        receive = np.zeros((len(alive) + len(crash), len(crash)), dtype=int)  # shape (4, 0)
        info.add_crash_info(CrashInfo(crash, alive, receive, round_num))

    # Round 3: crash=[1,2,3], alive=[0], receive=[[111],[111],[111],[111]] → shape (4,3)
    crash = [0, 1, 3]
    alive = [2]
    receive_bitstrings = ['100', '010', '100', '101']
    # Each [111] means 3 crashed senders (→ 3 bits); repeated for 4 nodes (3 crash + 1 alive)
    receive = np.array([[int(b) for b in bits] for bits in receive_bitstrings], dtype=int)
    info.add_crash_info(CrashInfo(crash, alive, receive, 3))

    return info

if __name__ == "__main__":
    info = create_info_manually()
    print(info)
    # You can add more logic here to use the created info as needed
    # For example, you could save it to a file or use it in further processing