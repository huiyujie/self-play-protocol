// original

// #ifndef PREFIX_GENERATOR_H
// #define PREFIX_GENERATOR_H

// #include <vector>

// class CombinationGenerator {
// public:
//     CombinationGenerator(int slots, int statesPerSlot, int threadCount);

//     // Runs the generation logic
//     void run_generator();

//     // Returns all generated combinations
//     const std::vector<std::vector<int>>& getCombinations() const;

// private:
//     int s;   // Total slots
//     int st;  // States per slot
//     int t;   // Number of threads
//     int k;   // Prefix length

//     std::vector<std::vector<int>> combinations; // Stores each thread's combination

//     void computePrefixLength();
//     std::vector<int> generatePrefix(int index);
//     void printCombination(const std::vector<int>& combo);
// };

// #endif // PREFIX_GENERATOR_H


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


