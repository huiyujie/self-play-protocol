from enum import Enum

meaning_mapping = {
    0: "NoVote",
    1: "Vote",
    2: "Selected",
    3: "NoSelected",
}

class State(Enum):
    NoVote = 0
    Vote = 1
    Selected = 2
    NoSelected = 3