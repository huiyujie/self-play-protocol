from enum import Enum


class State(Enum):
    Abort = 0
    Commit = 1
    DoNothing = 2
    Lost = 3
    LocalAbort = 4
    LocalCommit = 5
    Dummy = 6


meanings = {
    0: "Abort",
    1: "Commit",
    2: "DoNothing",
    3: "Lost",
    4: "LocalAbort",
    5: "LocalCommit",
    6: "Dummy",
}
