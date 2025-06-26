#ifndef TRANSITION_H
#define TRANSITION_H

#include <memory>
#include <string>
#include <vector>

#include "z3++.h"

class Transition {
   public:
    Transition(const std::vector<std::string>& combs, const std::string& edge, int id, int round)
        : combs(combs), edge(edge), id(id), round(round) {}

    std::vector<std::string> combs;
    std::string edge;
    int id;
    int round;
};

using TransitionPtr = std::shared_ptr<Transition>;

class TransitionZ3 {
   public:
    TransitionZ3(z3::context& context) : combs(z3::expr_vector(context)), action(z3::expr(context)) {}

    int id;
    int round;
    z3::expr_vector combs;
    z3::expr action;
};

using TransitionZ3Ptr = std::shared_ptr<TransitionZ3>;

#endif