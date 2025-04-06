// original

// #include <argparser.h>
// #include <iostream>
// #include "verifier.h"
// #include <omp.h>
// #include <fstream>
// #include "chrono"
// #include "prefix_generator.h"

// void finalize_results(int cnt,int threads){
//     std::cout<<"\nResults:"<<std::endl;
//     if (cnt<threads) {
//         std::cout << "System is sat, so there ARE inputs that violate correctness:" << std::endl;
//         std::cout << "Protocol is INCORRECT" << std::endl;
//     } else if (cnt==threads) {
//         std::cout << "System is unsat, so there are no inputs that violate correctness" << std::endl;
//         std::cout << "Protocol is CORRECT" << std::endl;
//     } else {
//         std::cout << "Unknown solution: couldn't identify whether there was a solution" << std::endl;
//     }
// }
// int main(int argc, char *argv[]) {
//     argp_parse(&argp_t, argc, argv, 0, 0, nullptr);
//     std::cout << "Protocol: " << protocol << std::endl;
//     State state = State(protocol);

//     std::string mode;
//     if (protocol == "distributed_locking")
//         mode = "node_dependent";
//     else
//         mode = "node_independent";
//     std::cout << mode << std::endl;
//     // Executing the protocol and verification process in parallel and collecting the success results into a counter to make a decision on the final result.
//     int cnt = 0;

//         // Generate prefix combinations.

//     int threads = 15;
//     omp_set_num_threads(threads);

//     CombinationGenerator combinationGenerator(num_nodes,state.initial.size(),threads);
//     combinationGenerator.run_generator();
//     const std::vector<std::vector<int>>& combinations=combinationGenerator.getCombinations();
//     for(int i=0;i<threads;i+=1){
//         std::string thread_file = "/tmpfs/thread_" + std::to_string(i);

//         // Copy the original transition file to a thread-specific file
//         std::ifstream src(transition_file, std::ios::binary);
//         std::ofstream dst(thread_file, std::ios::binary);

//         if (!src) std::cout << "Error: Unable to open transition file " << transition_file << std::endl;
//         if (!dst) std::cout << "Error: Unable to create thread file " << thread_file << std::endl;
//         dst << src.rdbuf();
//         dst.flush();
//     }


//     #pragma omp parallel for reduction(+:cnt)
//     for(int i=0;i<threads;i+=1){

//         auto start1 = std::chrono::high_resolution_clock::now();
//         std::time_t start1_time = std::chrono::system_clock::to_time_t(std::chrono::time_point_cast<std::chrono::system_clock::duration>(start1));
//         std::cout << "Initialization start Time: " << std::ctime(&start1_time);

//         std::string thread_file = "/tmpfs/thread_" + std::to_string(i);
        
//         SMVerifier ver(state.all, protocol, num_nodes, num_rounds, mode);
//         std::cout << "Adding transitions" << std::endl;
//         ver.add_transitions(ver.read_from_transitions_file(thread_file));
//         std::cout << "Asserting protocol" << std::endl;
//         ver.initialize_states(state);

//         auto end1 = std::chrono::high_resolution_clock::now();
//         std::time_t end1_time = std::chrono::system_clock::to_time_t(std::chrono::time_point_cast<std::chrono::system_clock::duration>(end1));
//         std::cout << "Initialization end Time: " << std::ctime(&end1_time);

//         auto duration1 = std::chrono::duration_cast<std::chrono::milliseconds>(end1 - start1);
//         std::cout << "Initialisation: " << duration1.count()/1000.0 << " s" << std::endl;
        
//         auto start2 = std::chrono::high_resolution_clock::now();
//         std::time_t start2_time = std::chrono::system_clock::to_time_t(std::chrono::time_point_cast<std::chrono::system_clock::duration>(start2));
//         std::cout << "Run protocol start Time: " << std::ctime(&start2_time);


//         ver.run_protocol(state,combinations[i]);


//         auto end2 = std::chrono::high_resolution_clock::now();
//         std::time_t end2_time = std::chrono::system_clock::to_time_t(std::chrono::time_point_cast<std::chrono::system_clock::duration>(end2));
//         std::cout << "Run protocol end Time: " << std::ctime(&end2_time);


//         auto duration2 = std::chrono::duration_cast<std::chrono::milliseconds>(end2 - start2);
//         std::cout << "Run protocol: " << duration2.count()/1000.0 << " s" << std::endl;
//         std::cout << "Verifying" << std::endl;

//         auto start3 = std::chrono::high_resolution_clock::now();
//         std::time_t start3_time = std::chrono::system_clock::to_time_t(std::chrono::time_point_cast<std::chrono::system_clock::duration>(start3));
//         std::cout << "Verification start Time: " << std::ctime(&start3_time);
        
//         if(ver.verify_with_multiple_cs(1)){
//             cnt += 1;
//         }
//         auto end3 = std::chrono::high_resolution_clock::now();
//         std::time_t end3_time = std::chrono::system_clock::to_time_t(std::chrono::time_point_cast<std::chrono::system_clock::duration>(end3));
//         std::cout << "Verification end Time: " << std::ctime(&end3_time);

//         auto duration3 = std::chrono::duration_cast<std::chrono::milliseconds>(end3 - start3);
//         std::cout << "Verification " << duration3.count()/1000.0 << " s" << std::endl;
//     }
//     auto start4 = std::chrono::high_resolution_clock::now();
//     finalize_results(cnt,threads);
//     auto end4 = std::chrono::high_resolution_clock::now();
//     auto duration4 = std::chrono::duration_cast<std::chrono::milliseconds>(end4 - start4);
//     std::cout << "Finalize: " << duration4.count() << "ms" << std::endl;
//     Z3_finalize_memory();
// }



#include <mpi.h>
#include <omp.h>
#include <iostream>
#include <fstream>
#include <vector>
#include <cmath>
#include <string>
#include <cstring>
#include <sstream>
#include "verifier.h"
#include "argparser.h"
#include "prefix_generator.h"  // CombinationGenerator

void finalize_results(int cnt, int total) {
    std::cout << "\nResults:\n";
    if (cnt < total) {
        std::cout << "System is sat: Protocol is INCORRECT\n";
    } else if (cnt == total) {
        std::cout << "System is unsat: Protocol is CORRECT\n";
    } else {
        std::cout << "Unknown solution.\n";
    }
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, world_size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);

    argp_parse(&argp_t, argc, argv, 0, 0, nullptr);

    State state = State(protocol);
    std::string mode = (protocol == "distributed_locking") ? "node_dependent" : "node_independent";

    int start_states = state.initial.size();
    int total_combinations = std::pow(start_states, prefix_length);
    int chunk_size = (total_combinations + world_size - 1) / world_size;

    if (rank == 0 && world_size > total_combinations) {
        std::cerr << "Warning: More processes (" << world_size << ") than prefix combinations (" 
                  << total_combinations << "). Some ranks will be idle.\n";
    }

    std::vector<std::vector<int>> all_prefixes;
    std::vector<std::vector<int>> my_prefixes;

    if (rank == 0) {
        CombinationGenerator gen(num_nodes, start_states, prefix_length);
        gen.run_generator();
        all_prefixes = gen.getCombinations();

        for (int r = 1; r < world_size; ++r) {
            int start = r * chunk_size;
            if (start >= total_combinations) {
                int len = 0;
                MPI_Send(&len, 1, MPI_INT, r, 0, MPI_COMM_WORLD);
                continue;
            }
            int end = std::min(start + chunk_size, total_combinations);
            int len = end - start;
            MPI_Send(&len, 1, MPI_INT, r, 0, MPI_COMM_WORLD);
            for (int j = start; j < end; ++j) {
                MPI_Send(all_prefixes[j].data(), prefix_length, MPI_INT, r, 0, MPI_COMM_WORLD);
            }
        }

        int my_end = std::min(chunk_size, total_combinations);
        my_prefixes.assign(all_prefixes.begin(), all_prefixes.begin() + my_end);
    } else {
        int len = 0;
        MPI_Recv(&len, 1, MPI_INT, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        if (len == 0) {
            // No work assigned
            int local_success = 0, global_success = 0;
            MPI_Reduce(&local_success, &global_success, 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
            MPI_Finalize();
            return 0;
        }

        my_prefixes.resize(len, std::vector<int>(prefix_length));
        for (int i = 0; i < len; ++i) {
            MPI_Recv(my_prefixes[i].data(), prefix_length, MPI_INT, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        }
    }

    int local_success = 0;
    int threads = my_prefixes.size();
    if (threads == 0) {
        MPI_Reduce(&local_success, &local_success, 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
        MPI_Finalize();
        return 0;
    }

    omp_set_num_threads(threads);

    #pragma omp parallel for reduction(+:local_success)
    for (int i = 0; i < threads; ++i) {
        std::ostringstream combo;
        for (int v : my_prefixes[i]) combo << v << " ";
        #pragma omp critical
        std::cout << "[Rank " << rank << " | Thread " << i << "] Assigned Prefix: [" << combo.str() << "]\n";

        std::string thread_file = "/tmpfs/thread_" + std::to_string(i);
        std::ifstream src(transition_file, std::ios::binary);
        std::ofstream dst(thread_file, std::ios::binary);
        dst << src.rdbuf();
        dst.flush();

        SMVerifier ver(state.all, protocol, num_nodes, num_rounds, mode);
        ver.add_transitions(ver.read_from_transitions_file(thread_file));
        ver.initialize_states(state);
        ver.run_protocol(state, my_prefixes[i]);

        if (ver.verify_with_multiple_cs(1)) {
            local_success++;
        }
    }

    int global_success = 0;
    MPI_Reduce(&local_success, &global_success, 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        finalize_results(global_success, total_combinations);
    }

    Z3_finalize_memory();
    MPI_Finalize();
    return 0;
}

