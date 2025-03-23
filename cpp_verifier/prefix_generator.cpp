#include "prefix_generator.h"
#include <iostream>
#include <cmath>
#include <omp.h>

CombinationGenerator::CombinationGenerator(int slots, int statesPerSlot, int threadCount)
    : s(slots), st(statesPerSlot), t(threadCount), k(0) {
    computePrefixLength();
}

void CombinationGenerator::computePrefixLength() {
    k = 1;
    while (std::pow(st, k) < t) {
        k++;
    }
}

std::vector<int> CombinationGenerator::generatePrefix(int index) {
    std::vector<int> prefix(k, 0);
    for (int i = k - 1; i >= 0; --i) {
        prefix[i] = index % st;
        index /= st;
    }
    return prefix;
}

void CombinationGenerator::printCombination(const std::vector<int>& combo) {
    for (int val : combo) {
        std::cout << val << " ";
    }
    std::cout << "\n";
}

void CombinationGenerator::run_generator() {
    combinations.resize(t); // reserve space

    std::cout << "Prefix length needed: " << k << "\n";

    #pragma omp parallel num_threads(t)
    {
        int tid = omp_get_thread_num();
        std::vector<int> prefix = generatePrefix(tid);

        #pragma omp critical
        {
            combinations[tid] = prefix;
            std::cout << "Thread " << tid << " prefix: ";
            printCombination(prefix);
        }
    }
}

const std::vector<std::vector<int>>& CombinationGenerator::getCombinations() const {
    return combinations;
}
