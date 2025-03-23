#include <argparser.h>
#include <iostream>
#include "verifier.h"
#include <omp.h>
#include <fstream>
#include "chrono"
#include "prefix_generator.h"

void finalize_results(int cnt,int threads){
    std::cout<<"\nResults:"<<std::endl;
    if (cnt<threads) {
        std::cout << "System is sat, so there ARE inputs that violate correctness:" << std::endl;
        std::cout << "Protocol is INCORRECT" << std::endl;
    } else if (cnt==threads) {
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
    // Executing the protocol and verification process in parallel and collecting the success results into a counter to make a decision on the final result.
    int cnt = 0;

        // Generate prefix combinations.

    int threads = 16;
    omp_set_num_threads(threads);

    CombinationGenerator combinationGenerator(num_nodes,state.initial.size(),threads);
    combinationGenerator.run_generator();
    const std::vector<std::vector<int>>& combinations=combinationGenerator.getCombinations();
    for(int i=0;i<threads;i+=1){
        std::string thread_file = "/tmpfs/thread_" + std::to_string(i);

        // Copy the original transition file to a thread-specific file
        std::ifstream src(transition_file, std::ios::binary);
        std::ofstream dst(thread_file, std::ios::binary);

        if (!src) std::cout << "Error: Unable to open transition file " << transition_file << std::endl;
        if (!dst) std::cout << "Error: Unable to create thread file " << thread_file << std::endl;
        dst << src.rdbuf();
        dst.flush();
    }


    #pragma omp parallel for reduction(+:cnt)
    for(int i=0;i<threads;i+=1){

        auto start1 = std::chrono::high_resolution_clock::now();
        std::time_t start1_time = std::chrono::system_clock::to_time_t(std::chrono::time_point_cast<std::chrono::system_clock::duration>(start1));
        std::cout << "Initialization start Time: " << std::ctime(&start1_time);

        std::string thread_file = "/tmpfs/thread_" + std::to_string(i);
        
        SMVerifier ver(state.all, protocol, num_nodes, num_rounds, mode);
        std::cout << "Adding transitions" << std::endl;
        ver.add_transitions(ver.read_from_transitions_file(thread_file));
        std::cout << "Asserting protocol" << std::endl;
        ver.initialize_states(state);

        auto end1 = std::chrono::high_resolution_clock::now();
        std::time_t end1_time = std::chrono::system_clock::to_time_t(std::chrono::time_point_cast<std::chrono::system_clock::duration>(end1));
        std::cout << "Initialization end Time: " << std::ctime(&end1_time);

        auto duration1 = std::chrono::duration_cast<std::chrono::milliseconds>(end1 - start1);
        std::cout << "Initialisation: " << duration1.count()/1000.0 << " s" << std::endl;
        
        auto start2 = std::chrono::high_resolution_clock::now();
        std::time_t start2_time = std::chrono::system_clock::to_time_t(std::chrono::time_point_cast<std::chrono::system_clock::duration>(start2));
        std::cout << "Run protocol start Time: " << std::ctime(&start2_time);


        ver.run_protocol(state,combinations[i]);


        auto end2 = std::chrono::high_resolution_clock::now();
        std::time_t end2_time = std::chrono::system_clock::to_time_t(std::chrono::time_point_cast<std::chrono::system_clock::duration>(end2));
        std::cout << "Run protocol end Time: " << std::ctime(&end2_time);


        auto duration2 = std::chrono::duration_cast<std::chrono::milliseconds>(end2 - start2);
        std::cout << "Run protocol: " << duration2.count()/1000.0 << " s" << std::endl;
        std::cout << "Verifying" << std::endl;

        auto start3 = std::chrono::high_resolution_clock::now();
        std::time_t start3_time = std::chrono::system_clock::to_time_t(std::chrono::time_point_cast<std::chrono::system_clock::duration>(start3));
        std::cout << "Verification start Time: " << std::ctime(&start3_time);
        
        if(ver.verify_with_multiple_cs(1)){
            cnt += 1;
        }
        auto end3 = std::chrono::high_resolution_clock::now();
        std::time_t end3_time = std::chrono::system_clock::to_time_t(std::chrono::time_point_cast<std::chrono::system_clock::duration>(end3));
        std::cout << "Verification end Time: " << std::ctime(&end3_time);

        auto duration3 = std::chrono::duration_cast<std::chrono::milliseconds>(end3 - start3);
        std::cout << "Verification " << duration3.count()/1000.0 << " s" << std::endl;
    }
    auto start4 = std::chrono::high_resolution_clock::now();
    finalize_results(cnt,threads);
    auto end4 = std::chrono::high_resolution_clock::now();
    auto duration4 = std::chrono::duration_cast<std::chrono::milliseconds>(end4 - start4);
    std::cout << "Finalize: " << duration4.count() << "ms" << std::endl;
    Z3_finalize_memory();
}