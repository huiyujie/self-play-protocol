from enum import Enum

meaning_mapping = {
    0: "Enter",
    1: "NoEnter",
    2: "Need",
    3: "NoNeed",
}
class State(Enum):
    Enter = 0
    NoEnter = 1
    Need = 2
    NoNeed = 3