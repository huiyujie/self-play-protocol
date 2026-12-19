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
