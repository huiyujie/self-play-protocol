import argparse
from selfpp import SMVerifier


def main():
    parser = argparse.ArgumentParser(description="Verify the learned model")
    parser.add_argument("-t", default="transitions.txt", type=str, help="path to the transitions list")
    parser.add_argument("-n", default=3, type=int, help="number of nodes the model was trained for")
    parser.add_argument("-r", default=1, type=int, help="how many rounds does the model use")
    args = parser.parse_args()

    states = ["Enter", "NoEnter", "Need", "NoNeed"]
    startTypes = ["Need", "NoNeed"]
    earlyDecisionTypes = ["Enter", "NoEnter"]
    ver = SMVerifier(states, args.n, "node_dependent")

    print("Adding transitions")
    transitions = ver.read_from_transitions_file(args.t, 1)
    ver.add_transitions(transitions)

    print("Asserting protocol")
    ver.assert_protocol("distributed_locking", args.r, startTypes, [], earlyDecisionTypes)
    
    print("Verifying")
    ver.verify()

    # Clean up resources
    ver.remove_transitions()

if __name__=='__main__':
    main()
