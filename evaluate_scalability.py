from collections import defaultdict
import time

import numpy as np

from SelfEnv_2round_4digits import SelfEnv_2round_4digits
from SelfEnv_2round_4digits_EA import SelfEnv_2round_4digits_EA
from inference import inference_all, get_all_settings, inference_all_parallel
from mc import mc_control_epsilon_greedy
from timer import Timer


def evaluate_scalability():
    # for players in [3, 5, 7, 9, 11, 13]:
    total_time = Timer("overall")
    infer_time = Timer("infer")
    train_time = Timer("train")

    for players in range(3, 5, 2):
        test_settings = get_all_settings(players)
        returns = {"sum":defaultdict(float), "count":defaultdict(float)}
        env = SelfEnv_2round_4digits_EA(players=players)
        iteration = 3000
        total_iter = 0
        step = 0
        Q = defaultdict(lambda: np.zeros(env.action_space.n))
        total_time.reset_timer()
        infer_time.reset_timer()
        train_time.reset_timer()
        total_time.start()
        while True:
            train_time.start()
            Q, stats = mc_control_epsilon_greedy(env, iteration, returns=returns, checkpoint=Q, epsilon=0.5)
            train_time.stop()

            infer_time.start()
            ret = inference_all_parallel(env.players, Q, test_settings)
            infer_time.stop()

            total_iter += iteration
            # all cases passed
            if ret == 0:
                total_time.stop()
                print(f"Number of players: {players}")
                print(f"Eval steps: {step}")
                print(f"Finish with {total_iter} iterations and {total_time.get_time()/60:0.2f} minutes")
                break
            else:
                iteration = 2 ** players * 1000

            step += 1

        print(f"Time on training: {train_time.get_time()/60:0.2f} minutes")
        print(f"Time on inference: {infer_time.get_time()/60:0.2f} minutes")

if __name__ == '__main__':
    evaluate_scalability()