import enum

meaning_mapping = {
    0: "Zero",
    1: "One",
    2: "DoNothing_Zero",
    3: "DoNothing_One",
    4: "Lost",
    5: "LocalZero",
    6: "LocalOne",
    7: "Dummy",
}


class State(enum.Enum):
    Zero = 0
    One = 1
    DoNothing_Zero = 2
    DoNothing_One = 3
    Lost = 4
    LocalZero = 5
    LocalOne = 6
    Dummy = 7
