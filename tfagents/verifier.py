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

    # Lost type, set to z3 type if it's possible for a message to be lost
    lost_types = None

    solver = z3.Solver()
    constraints = []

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
                        list(map(lambda y: self.type_mapping[y], x[0])),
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

    def get_lost_types(self):
        """
        Get the interal types that correspond to lost messages
        """
        return self.lost_types

    def phase(self, in_states, n):
        """
        A phase of transitions. For internal use.

        Adds contraints for transitioning the state machine.

        n identifies which phase this is.

        returns:
            the states of the nodes after the transitions
        """

        out_states = [[z3.Const(f"p{n}n{j}s{i}", self.state_type) for i in range(self.num_nodes)] for j in range(self.num_nodes)]
        for (in_state, out_state) in zip(in_states, out_states):
            for t in self.transitions:
                self.constraints.append(
                    z3.Implies(
                        z3.And([u == v for (u, v) in zip(t[0], in_state)]),
                        z3.And([z3.Or(u == t[1], z3.Or([u == v for v in self.get_lost_types()])) for u in out_state])
                    )
                )

        return out_states

    def assert_protocol(self, properties, phases, lost_types):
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
        self.lost_types = lost_types
        start = [[z3.Const(f"p0n{j}s{i}", self.state_type) for i in range(self.num_nodes)] for j in range(self.num_nodes)]
        curr_states = start
        all_states = []

        for pn in range(phases):
            all_states.append(curr_states)
            curr_states = self.phase(curr_states, pn+1)

        # The final output state of each node based on the states in the final phase
        end_states = [z3.Const(f"f_n{i}", self.state_type) for i in range(self.num_nodes)]

        for (curr_state, end_state) in zip(curr_states, end_states):
            for t in self.transitions:
                self.constraints.append(
                    z3.Implies(
                        z3.And([u == v for (u, v) in zip(t[0], curr_state)]),
                        z3.And([end_state == t[1]])
                    )
                )

        all_states.append(end_states) 
        self.constraints.append(properties(start, end_states, all_states))
        self.solver.add(z3.Not(z3.And(self.constraints)))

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
        result = self.solver.check()
        if result == z3.sat:
            print("system is sat, so there ARE inputs that violate correctness:")
            print(self.solver.model())
            print("protocol is INCORRECT")
            print("Solver statistics:")
            print(self.solver.statistics())
            return False
        elif result == z3.unsat:
            print("system is unsat, so there are no inputs that violate correctness")
            print("protocol is CORRECT")
            print("Solver statistics:")
            print(self.solver.statistics())
            return True
        else:
            print("unknown solution: couldn't identify whether there was a solution")
            print("Solver statistics:")
            print(self.solver.statistics())
            return False
