#include <argparser.h>
#include <iostream>
#include "verifier.h"
#include <omp.h>

void finalize_results(std::vector<bool> results,int start_states_count){
    int cnt = 0;
    #pragma omp parallel for reduction(+:cnt)
    for (int i = 0; i < results.size(); i++) {
        if (results[i] == true) {
            cnt += 1;
        }
    }
    std::cout<<"\nResults:"<<std::endl;
    if (cnt<start_states_count) {
        std::cout << "System is sat, so there ARE inputs that violate correctness:" << std::endl;
        std::cout << "Protocol is INCORRECT" << std::endl;
    } else if (cnt==start_states_count) {
        std::cout << "System is unsat, so there are no inputs that violate correctness" << std::endl;
        std::cout << "Protocol is CORRECT" << std::endl;
    } else {
        std::cout << "Unknown solution: couldn't identify whether there was a solution" << std::endl;
    }
}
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
    ver.initialize_states(state);
    bool fail_flag=false;
    std::vector<bool> results;
    #pragma omp parallel for
    for(int i=0;i<ver.get_start_types().size();i+=1){
        std::cout<<"\nStart state: "<<ver.get_start_types()[i]<<std::endl;
        ver.run_protocol(state,i);
        std::cout << "Verifying" << std::endl;
        #pragma omp critical
        results.push_back(ver.verify());
    }
    finalize_results(results,ver.get_start_types().size());
    Z3_finalize_memory();
}
