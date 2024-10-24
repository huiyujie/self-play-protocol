import numpy as np
from primary_backup.State import State as PBState


class ActionFreezer:
    def __init__(self, protocol, enable_freeze=True):
        if protocol == "primary_backup":
            self.freeze_action = primary_backup_freeze_action_rules
            if enable_freeze:
                print(primary_backup_rule_description())
        elif protocol == "atomic_commit":
            self.freeze_action = atomic_commit_freeze_action
        else:
            raise ValueError("Unsupported protocol")
        self.protocol = protocol
        self.enable_freeze = enable_freeze

    def apply_freeze_rules(self, state):
        return self.freeze_action(state)

    def is_freezed(self):
        return self.enable_freeze


# Define any customized freeze_action function here
def primary_backup_freeze_action_rules(state):
    # rule1
    if np.array_equal(
        state,
        [
            PBState.LocalOne.value,
            PBState.Dummy.value,
            PBState.LocalOne.value,
            PBState.Dummy.value,
            PBState.LocalOne.value,
            PBState.Dummy.value,
        ],
    ):
        return PBState.DoNothing_One.value

    # rule2
    if np.array_equal(
        state,
        [
            PBState.LocalZero.value,
            PBState.Dummy.value,
            PBState.LocalZero.value,
            PBState.Dummy.value,
            PBState.LocalZero.value,
            PBState.Dummy.value,
        ],
    ):
        return PBState.DoNothing_Zero.value

    return None


def primary_backup_rule_description():
    return {
        "rule1": "If the state is [LocalOne, Dummy, LocalOne, Dummy, LocalOne, Dummy], then choose DoNothing_One",
        "rule2": "If the state is [LocalZero, Dummy, LocalZero, Dummy, LocalZero, Dummy], then choose DoNothing_Zero",
    }


def atomic_commit_freeze_action(freezer: ActionFreezer):
    pass
