import z3
import itertools

import SM, verifier

num_nodes = 3

# Create a verifier instance, using the SM.State Enum
# as the states in the state machine, with 5 participating
# nodes
ver = verifier.SMVerifier(SM.State, 3)


"""
Purely for example
Defines a set of transitions that is trivially correct for
the atomic commmit protocol. This would be replaced with an
exaustive list of evaluations of the model.
Returns an exhaustive list of possible transitions of the form
[
    [["LocalCommit", ..., "LocalCommit"], "Commit"],
    ...
]
"""
def dummy_correct_model(n):
    transitions = []
    node_states = [list(map(lambda x: x.name, SM.State))] * n
    for t in itertools.product(*node_states):
        comb = list(t)
        if all(map(lambda x: x == SM.State.Commit.name or x == SM.State.LocalCommit.name, comb)):
            transitions.append([comb, SM.State.Commit.name])
        elif all(map(lambda x: x == SM.State.Abort.name or x == SM.State.LocalAbort.name, comb)):
            transitions.append([comb, SM.State.Abort.name])
        elif any(map(lambda x: x == SM.State.Lost_R1.name or x == SM.State.Lost_R2.name, comb)):
            transitions.append([comb, SM.State.DoNothingCommit.name])
        else:
            transitions.append([comb, SM.State.DoNothingCommit.name])

    return transitions

# Inverse of the dummy correct model, always wrong
def dummy_incorrect_model(n):
    transitions = []
    node_states = [list(map(lambda x: x.name, SM.State))] * n
    for t in itertools.product(*node_states):
        comb = list(t)
        if all(map(lambda x: x == SM.State.Commit.name or x == SM.State.LocalCommit.name, comb)):
            transitions.append([comb, SM.State.Abort.name])
        elif all(map(lambda x: x == SM.State.Abort.name or x == SM.State.LocalAbort.name, comb)):
            transitions.append([comb, SM.State.Commit.name])
        else:
            transitions.append([comb, SM.State.Abort.name])

    return transitions



def read_from_transitions_file(path):
    transitions = []
    state_mapping = {f"{s.value}": s.name for s in SM.State}
    with open(path, "r") as f:
        lines = f.readlines()
        for line in lines:
            edge = line.strip().split(":")
            inputs = edge[0].split(",")
            comb = list(map(lambda x: state_mapping[x], inputs))
            transitions.append([comb, state_mapping[edge[1]]])

    return transitions

"""
Properties of the atomic commit protocol we want to enforce.
start and end are lists of z3 variables of equal length.

start is the list of z3 variables representing the initial state of the nodes

end is the list of z3 variables representing the final state of the nodes
"""
"""
1. if all initial states are commit, then all the final states must be commit
2. if at least one of the initial states are Abort, then all the final states should be Abort
3. if there is a lost message in one of the phases, then both abort and commit do not show up together in the end states
"""
def atomic_commit(start_states, end_states, all_decisions, all_messages):

    # Does a lost message appear somewhere in the message exchange portions
    lost_message = z3.Or(
        [
            z3.Or(
                        [
                            z3.Or(
                                [
                                    z3.Or([state == lt for lt in ver.get_lost_types()])
                                    for state in node
                                ]
                            )
                            for node in phase
                        ]
            )
            for phase in all_messages
        ]
    )

    prop1 = z3.Implies(
            # if there is NOT a lost message
            z3.Not(lost_message),
            # then all local commits should result in all commits
            z3.Implies(
                z3.And([u == ver.get_type("LocalCommit") for u in start_states]),
                z3.And([z3.Or([d[n] == ver.get_type("Commit") for d in all_decisions]) for n in range(ver.num_nodes)])
            )
    )

    prop2 = z3.Implies(
            # if there is NOT a lost message
            z3.Not(lost_message),
            # then a single local abort should result in abort
            z3.Implies(
                z3.Or([u == ver.get_type("LocalAbort") for u in start_states]),
                z3.And([z3.Or([d[n] == ver.get_type("Abort") for d in all_decisions]) for n in range(ver.num_nodes)])
            )
    )

    prop3 = z3.Implies(
            # if there is a lost message
            lost_message,
            # then both abort and commit do not show up in the end states
            z3.Not(
                z3.And(
                    z3.Or([z3.Or([d[n] == ver.get_type("Commit") for d in all_decisions]) for n in range(ver.num_nodes)]),
                    z3.Or([z3.Or([d[n] == ver.get_type("Abort") for d in all_decisions]) for n in range(ver.num_nodes)])
                )
            )
    )

    prop4 = z3.Not(
        z3.And(
            z3.Or([z3.Or([n == ver.get_type("Commit") for n in p]) for p in all_decisions]),
            z3.Or([z3.Or([n == ver.get_type("Abort") for n in p]) for p in all_decisions])
        )
    )

    # if the start state is LocalAbort, not of the decisions should be Commit
    prop5 = z3.And(
            [
                z3.Implies(
                    start == ver.get_type("LocalAbort"),
                    z3.Not(
                        z3.Or([d[n] == ver.get_type("Commit") for d in all_decisions])
                    )
                )
                for n, start in enumerate(start_states)
            ]
    )

    # each nodes comes to a maximum of one decision
    prop6 = z3.And(
        [
            z3.Sum([z3.If(z3.Or(d[n] == ver.get_type("Abort"), d[n] == ver.get_type("Commit")), 1, 0) for d in all_decisions]) < 2
            for n in range(ver.num_nodes)
        ]
    )

    return z3.And(prop1, prop2, prop3, prop4, prop5, prop6)

# Add the transitions to the verifer
print("Adding transitions")
ver.add_transitions(read_from_transitions_file("transitions_strict.txt"))

# Add the properties of the protocol we want to ensure are satisfied, and how many phases will take place
print("Asserting protocol")
ver.assert_protocol(
        atomic_commit, # function that asserts properties of the protocol
        2, # number of rounds
        [ver.get_type("LocalCommit"), ver.get_type("LocalAbort")], # possible states for nodes to start in
        [ver.get_type("Lost_R1"), ver.get_type("Lost_R2")], # types that represent lost messages
        [ver.get_type("Commit"), ver.get_type("Abort")]
)

# Verify the protocol, this can take awhile depending on the complexity of the protocol and number of nodes
print("Verifying")
ver.verify()
