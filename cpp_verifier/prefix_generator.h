#ifndef PREFIX_GENERATOR_H
#define PREFIX_GENERATOR_H

#include <vector>

class CombinationGenerator {
private:
    int s, st, k, total_combinations;
    std::vector<std::vector<int>> combinations;

public:
    CombinationGenerator(int slots, int statesPerSlot, int prefixLength);
    std::vector<int> generatePrefix(int index);
    void run_generator();
    const std::vector<std::vector<int>>& getCombinations() const;
    int getTotalCombinations() const;
    int getPrefixLength() const;
};

#endif


