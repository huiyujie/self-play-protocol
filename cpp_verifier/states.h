#ifndef STATES_H
#define STATES_H

#include <map>
#include <string>
#include <vector>

class State {
   public:
    std::vector<std::string> all;
    std::vector<std::string> initial;
    std::vector<std::string> decision;
    std::vector<std::string> lost;
    std::string protocol;

    State(std::string protocol) {
        if (protocol == "atomic_commit") {
            all = {"Dummy", "Commit", "Abort", "DoNothing", "Lost_R1", "Lost_R2", "LocalAbort", "LocalCommit"};
            initial = {"LocalAbort", "LocalCommit"};
            decision = {"Commit", "Abort", "DoNothing"};
            lost = {"Lost_R1", "Lost_R2"};
        } else if (protocol == "distributed_locking") {
            all = {"Enter", "NoEnter", "Need", "NoNeed"};
            initial = {"Need", "NoNeed"};
            decision = {"Enter", "NoEnter"};
            lost = {};
        } else if (protocol == "primary_backup") {
            all = {"Zero", "One", "DoNothing_Zero", "DoNothing_One", "Lost", "LocalZero", "LocalOne", "Dummy"};
            initial = {"LocalZero", "LocalOne"};
            decision = {"Zero", "One", "DoNothing_Zero", "DoNothing_One"};
            lost = {"Lost"};
        }
    }
};

#endif