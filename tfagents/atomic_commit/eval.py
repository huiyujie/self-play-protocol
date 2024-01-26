
from tf_agents.trajectories import trajectory

import verifier, SM
from config import IS_ENCODED_HISTORY
from checkpoint import restore_policy
from verify_model import atomic_commit, extra_constraints
from visualize import get_transitions

def verify(policy, players, protocol, log=False):
    print("Verifying...")
    if IS_ENCODED_HISTORY:
        ver = verifier.SMVerifier(SM.State, players, mode="encoded")
    else:
        ver = verifier.SMVerifier(SM.State, players)
    ver.add_transitions(get_transitions(players, policy, protocol))
    ver.assert_protocol(
            atomic_commit, # function that asserts properties of the protocol
            2, # number of rounds
            [ver.get_type("LocalCommit"), ver.get_type("LocalAbort")], # possible states for nodes to start in
            [ver.get_type("Lost_R1"), ver.get_type("Lost_R2")], # types that represent lost messages
            [ver.get_type("Commit"), ver.get_type("Abort")],
            protocol_constraints=extra_constraints
    )
    if log:
        return ver.verify()
    return ver.verify_nolog()

if __name__ == "__main__":
    policy = restore_policy("chkpt/dqn_7p_strict_v0.1")
    ret = verify(policy, 7, True)
    print(ret)