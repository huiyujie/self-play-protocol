// original

// #include "prefix_generator.h"
// #include <iostream>
// #include <cmath>
// #include <omp.h>

// CombinationGenerator::CombinationGenerator(int slots, int statesPerSlot, int threadCount)
//     : s(slots), st(statesPerSlot), t(threadCount), k(0) {
//     computePrefixLength();
// }

// void CombinationGenerator::computePrefixLength() {
//     k = 1;
//     while (std::pow(st, k) < t) {
//         k++;
//     }
// }

// std::vector<int> CombinationGenerator::generatePrefix(int index) {
//     std::vector<int> prefix(k, 0);
//     for (int i = k - 1; i >= 0; --i) {
//         prefix[i] = index % st;
//         index /= st;
//     }
//     return prefix;
// }

// void CombinationGenerator::printCombination(const std::vector<int>& combo) {
//     for (int val : combo) {
//         std::cout << val << " ";
//     }
//     std::cout << "\n";
// }

// void CombinationGenerator::run_generator() {
//     combinations.resize(t); // reserve space

//     std::cout << "Prefix length needed: " << k << "\n";

//     #pragma omp parallel num_threads(t)
//     {
//         int tid = omp_get_thread_num();
//         std::vector<int> prefix = generatePrefix(tid);

//         #pragma omp critical
//         {
//             combinations[tid] = prefix;
//             std::cout << "Thread " << tid << " prefix: ";
//             printCombination(prefix);
//         }
//     }
// }

// const std::vector<std::vector<int>>& CombinationGenerator::getCombinations() const {
//     return combinations;
// }


// Updated CombinationGenerator with fixed prefix length support
#include "prefix_generator.h"
#include <cmath>
#include <omp.h>

CombinationGenerator::CombinationGenerator(int slots, int statesPerSlot, int prefixLength)
    : s(slots), st(statesPerSlot), k(prefixLength) {
    total_combinations = std::pow(st, k);
}

std::vector<int> CombinationGenerator::generatePrefix(int index) {
    std::vector<int> prefix(k, 0);
    for (int i = k - 1; i >= 0; --i) {
        prefix[i] = index % st;
        index /= st;
    }
    return prefix;
}

void CombinationGenerator::run_generator() {
    combinations.resize(total_combinations);
    #pragma omp parallel for
    for (int i = 0; i < total_combinations; ++i) {
        combinations[i] = generatePrefix(i);
    }
}

const std::vector<std::vector<int>>& CombinationGenerator::getCombinations() const {
    return combinations;
}

int CombinationGenerator::getTotalCombinations() const {
    return total_combinations;
}

int CombinationGenerator::getPrefixLength() const {
    return k;
}
