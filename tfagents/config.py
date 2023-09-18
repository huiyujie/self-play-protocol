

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
class configuration():
    def __init__(self, players, collect_iter, collect_episodes, iterations):
        self.rewards = {
            "Bad":-2000,
            "Good":100,
            "Neutral":-1,
        }
        self.players = players
        self.collect_iter = collect_iter
        self.collect_episodes = collect_episodes
        self.iterations = iterations
        self.all_commmits_ratio = 0.5
        self.crash_ratio = 0.5
        self.receive_crash_ratio = 0.5
        self.is_memory = False
        self.is_encoded_history = False

    def log(self):
        print("rewards: ", self.rewards)
        print("players: ", self.players)
        print("collect_iter: ", self.collect_iter)
        print("collect_episodes: ", self.collect_episodes)
        print("iterations: ", self.iterations)
        print("all_commmits_ratio: ", self.all_commmits_ratio)
        print("crash_ratio: ", self.crash_ratio)
        print("receive_crash_ratio: ", self.receive_crash_ratio)
        print("is_memory: ", self.is_memory)
        print("is_encoded_history: ", self.is_encoded_history)
