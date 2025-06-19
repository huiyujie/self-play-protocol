from enum import Enum


class State(Enum):
    Abort = 0
    Commit = 1
    DoNothing_Zero = 2
    DoNothing_One = 3
    Lost = 4
    LocalAbort = 5
    LocalCommit = 6
    Dummy = 7


meanings = {
    0: "Abort",
    1: "Commit",
    2: "DoNothing_Zero",
    3: "DoNothing_One",
    4: "Lost",
    5: "LocalAbort",
    6: "LocalCommit",
}
