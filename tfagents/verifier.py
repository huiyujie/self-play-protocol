import copy
import z3

class SMVerifier():

    # Define the possible transitions through the state machine
    transitions = []
    transitions_file = None

    # Algebraic datatype for z3, mirrors the Enum passed in
    state_type = None
    type_mapping = {}

    # Number of nodes participating in the protocol
    num_nodes = 0

    solver = z3.Solver()

    def __init__(self, states, num_nodes, threads=1): 
        """
        Creates a verifier instance.

        states is a python Enum. The internal z3 types are created from this Enum.
        It enumerates the possible states a node could be in.

        num_nodes is the number of nodes participating in the protocol. This parameter
        will have the greatest effect on runtime.

        threads is not yet implemented!
        """

        self.num_nodes = num_nodes
        
        enum_states = list(map(lambda s: s.name, states))
        State, verifier_states = z3.EnumSort("State", enum_states)
        self.state_type = State
        self.type_mapping = dict(zip(enum_states, verifier_states))

    def __repr__(self):
        return f"num_nodes: {self.num_nodes}\nstate_type: {self.state_type}\ntransitions: {self.transitions}"

    
    def add_transitions(self, transitions):
        """
        Adds the transtions list into the verifier.

        transitions is of the form:
        
        [
            [["LocalCommit", ..., "LocalCommit"], "Commit"],
            [["LocalCommit", ..., "LocalAbort"], "Abort"],
            ...
        ]

        Where the state names are the names of the enum values originally provided to the verifier
        """

        t = copy.deepcopy(transitions)
        self.transitions = list(
                map(
                    lambda x: (
                        map(lambda y: self.type_mapping[y], x[0]),
                        self.type_mapping[x[1]]
                    ),
                    t
                )
        )

    def get_type(self, name):
        """
        Get the internal z3 type representing the state with name

        name is the string representation of the Enum value you created the verifier with.
        """
        return self.type_mapping[name]

    def phase(self, in_states, n):
        """
        A phase of transitions. For internal use.

        Adds contraints for transitioning the state machine.

        n identifies which phase this is.

        returns:
            the states of the nodes after the transitions
        """

        out_states = [z3.Const(f"p{n}s{i}", self.state_type) for i in range(self.num_nodes)]
        for t in self.transitions:
            self.solver.add(
                z3.Implies(
                    z3.And([u == v for (u, v) in zip(t[0], in_states)]),
                    z3.And([u == t[1] for u in out_states])
                )
            )

        return out_states

    def assert_protocol(self, properties, phases):
        """
        Pass in the conditions for the protocol to be correct.

        Asserts the condition returned by the properties function. Pass in a function
        properties. This function needs to take 2 lists. The starting states of the protocol
        will be passed into the first parameter, and the final states will be passed into the
        second parameter.
        
        properties: [z3 variables for states] x [z3 variables for states] -> A z3 condition

        phases: how many phases to use, 2pc would be 2

        returns:
            A z3 condition that needs to be true for the protocol to be correct
        """

        start = [z3.Const(f"s{i}", self.state_type) for i in range(self.num_nodes)]
        curr_states = start
        for pn in range(phases):
            curr_states = self.phase(curr_states, pn)
        self.solver.add(z3.Not(properties(start, curr_states)))


    def verify(self):
        """
        Check the model created using z3.

        This should be the last function that is called. It depends on the constraints
        added by the other methods of this class.

        returns:
            true if the model is correct,
            false if the model is incorrect
        """

        print("Checking model! This might take awhile...")

        if self.solver.check() == z3.sat:
            print("system is sat, so there ARE inputs that violate correctness:")
            print(self.solver.model())
            print("protocol is INCORRECT")
            print("Solver statistics:")
            print(self.solver.statistics())
            return False
        else:
            print("system is unsat, so there are no inputs that violate correctness")
            print("protocol is CORRECT")
            print("Solver statistics:")
            print(self.solver.statistics())
            return True
