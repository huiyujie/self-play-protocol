import argparse
from selfpp import SMVerifier


def main():
    parser = argparse.ArgumentParser(description="Verify the learned model")
    parser.add_argument("-t", default="transitions.txt", type=str, help="Path to the transitions list")
    parser.add_argument("-n", default=3, type=int, help="Number of nodes the model was trained for")
    parser.add_argument("-r", default=1, type=int, help="How many rounds does the model use")
    parser.add_argument("-m", default=1, type=int, help="Running mode. Verify mode is 1, Dump model is 2. Default is 1")
    parser.add_argument("-d", default=2, type=int, help="Number of models. Default is 2")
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
    
    if args.m == 1:
        print("Verifying")
        ver.verify()
    elif args.m == 2:
        print(f"Dump {args.d} models")
        ver.dump_models(args.d)

    # Clean up resources
    ver.remove_transitions()

if __name__=='__main__':
    main()
