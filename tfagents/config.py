

'''
Store all the configuration here
rewards
players
collect_iter: number of iterations to collect data and train
collect_episodes: number of episodes to collect data in one collection iter
iterations: number of iterations to train in each collection iter
all_commits_ratio: percentage that all initial states are local commit during data collection
crash_ratio: possibility that a node will crash during data collection
receive_crash_ratio: possibility that an alive node can receive message from a crashing ndoe.
is_memory: whether use memorized value as trainning target
'''
REWARDS = {
    "Bad": -200,
    "Good": [20, 20, 20, 20, 20],
    "Neutral": -1,
}
ALL_COMMITS_RATIO = 0.5
CRASH_RATIO = 0.5
RECEIVE_CRASH_RATIO = 0.5
IS_ENCODED_HISTORY = False
FC_LAYER_PARAMS = (64, 32, 8, )
SUPPORT_PROTOCOLS = ["atomic_commit", "distributed_locking"]
class configuration():
    def __init__(self, players, protocol, collect_iter, collect_episodes, iterations):
        self.players = players
        self.protocol = protocol
        self.collect_iter = collect_iter
        self.collect_episodes = collect_episodes
        self.iterations = iterations
        self.is_memory = False

    def log(self):
        print("protocol: ", self.protocol)
        print("rewards: ", REWARDS)
        print("players: ", self.players)
        print("collect_iter: ", self.collect_iter)
        print("collect_episodes: ", self.collect_episodes)
        print("iterations: ", self.iterations)
        print("fc_layer_params: ", FC_LAYER_PARAMS)
        if self.protocol == "atomic_commit":
            print("all_commmits_ratio: ", ALL_COMMITS_RATIO)
            print("crash_ratio: ", CRASH_RATIO)
            print("receive_crash_ratio: ", RECEIVE_CRASH_RATIO)
            print("is_memory: ", self.is_memory)
            print("is_encoded_history: ", IS_ENCODED_HISTORY)
