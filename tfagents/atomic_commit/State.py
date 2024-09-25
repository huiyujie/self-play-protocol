from enum import Enum


class State(Enum):
    # LocalAbort = 0
    # LocalCommit = 1
    Commit = 1
    Abort = 2
    DoNothingCommit = 3
    Lost_R1 = 4
    Lost_R2 = 5
    LocalAbort = 6
    LocalCommit = 7
    Dummy = 0


meanings = {
    0: "Dummy",
    1: "C",
    2: "A",
    3: "DN",
    4: "L(R1)",
    5: "L(R2)",
    6: "LA",
    7: "LC",
}
