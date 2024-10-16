#include <argparser.h>
#include <iostream>
#include "verifier.h"

int main(int argc, char *argv[]) {
    argp_parse(&argp_t, argc, argv, 0, 0, nullptr);
    std::cout << "Protocol: " << protocol << std::endl;
    State state = State(protocol);

    std::string mode;
    if (protocol == "distributed_locking")
        mode = "node_dependent";
    else
        mode = "node_independent";
    std::cout << mode << std::endl;
    SMVerifier ver(state.all, protocol, num_nodes, num_rounds, mode);
    std::cout << "Adding transitions" << std::endl;
    ver.add_transitions(ver.read_from_transitions_file(transition_file));
    std::cout << "Asserting protocol" << std::endl;
    ver.run_protocol(state);

    std::cout << "Verifying" << std::endl;
    ver.verify();

    Z3_finalize_memory();
}