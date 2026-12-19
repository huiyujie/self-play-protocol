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
#include "prefix_generator.h"
#include <chrono>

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

    auto start_overall = std::chrono::high_resolution_clock::now();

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
        auto start_hr = std::chrono::high_resolution_clock::now();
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

        if (ver.verify_with_multiple_cs(examples_per_thread)) {
            local_success++;
        }

        auto end_hr = std::chrono::high_resolution_clock::now();
            auto duration_s = std::chrono::duration_cast<std::chrono::milliseconds>(end_hr - start_hr)/1000.0;
            std::cout << "Verification Duration: " << duration_s.count() << " ms" << std::endl;
    }

    int global_success = 0;
    MPI_Reduce(&local_success, &global_success, 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        finalize_results(global_success, total_combinations);
    }

    Z3_finalize_memory();
    MPI_Finalize();
    auto end_overall = std::chrono::high_resolution_clock::now();
    auto duration_overall = std::chrono::duration_cast<std::chrono::milliseconds>(end_overall - start_overall)/1000.0;
    std::cout << "Overall Verification Duration: " << duration_overall.count() << " ms" << std::endl;
    return 0;
}

