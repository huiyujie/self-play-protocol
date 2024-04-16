#include <fstream>
#include <iostream>

#include "verifier.h"

namespace
{
    std::vector<std::string> split_string(const std::string &s, const char delimiter)
    {
        std::vector<std::string> seglist;
        std::string segment;
        std::stringstream t(s);
        while (std::getline(t, segment, delimiter))
        {
            seglist.push_back(segment);
        }

        return seglist;
    }

    std::vector<std::any> read_from_transitions_file(const std::string &path, int mode = 0)
    {
        std::vector<std::any> transitions;

        std::unordered_map<std::string, std::string> state_mapping{{"0", "Enter"},
                                                                   {"1", "NoEnter"},
                                                                   {"2", "Need"},
                                                                   {"3", "NoNeed"}};

        std::ifstream file(path);
        std::string str;
        while (std::getline(file, str))
        {
            auto edge = split_string(str, ':');
            auto inputs = split_string(edge[0], ',');
            std::vector<std::string> comb;
            std::vector<std::any> line;
            if (mode == 0)
            {
                for (const auto &it : inputs)
                {
                    comb.push_back(state_mapping[it]);
                }
                line.push_back(comb);
                line.push_back(state_mapping[edge[1]]);
                transitions.push_back(line);
            }
            else
            {
                comb.push_back(inputs[0]);
                for (int i = 1; i < inputs.size(); i++)
                {
                    comb.push_back(state_mapping[inputs[i]]);
                }
                line.push_back(comb);
                int fk = std::stoi(edge[1]);
                line.push_back(state_mapping[std::to_string(fk)]);
                transitions.push_back(line);
            }
        }

        return transitions;
    }


    z3::expr distributed_locking(z3::expr_vector startStates,
                                 z3::expr_vector endStates,
                                 std::vector<z3::expr_vector> allDecisions,
                                 std::vector<std::vector<z3::expr_vector>> allMessages,
                                 SelfppCore::SMVerifier &ver)
    {
        z3::expr_vector final_ret(ver.get_context());
        int numNode = ver.get_num_nodes();
        z3::expr_vector prop1_constr(ver.get_context());
        for (int i = 0; i< numNode; i++)
        {
            for (int j = 0; j< numNode; j++)
            {
                if (i != j)
                {
                    prop1_constr.push_back( z3::implies(endStates[i] == ver.get_type("Enter"), endStates[j] != ver.get_type("Enter")));
                }
            }
        }
        auto prop1 = z3::mk_and(prop1_constr);
        final_ret.push_back(prop1);

        z3::expr_vector prop2_constr(ver.get_context());
        for (int i = 0; i < numNode; i++)
        {
            prop2_constr.push_back(z3::implies(startStates[i] == ver.get_type("NoNeed"), endStates[i] != ver.get_type("Enter")));
        }
        auto prop2 = z3::mk_and(prop2_constr);
        final_ret.push_back(prop2);

        z3::expr_vector zOr1(ver.get_context());
        for (int i = 0; i < numNode; i++)
        {
            zOr1.push_back(startStates[i] == ver.get_type("Need"));
        }
        auto lock_is_needed = z3::mk_or(zOr1);

        z3::expr_vector zOr2(ver.get_context());
        for (int i = 0; i < numNode; i++)
        {
            zOr2.push_back(endStates[i] == ver.get_type("Enter"));
        }
        auto lock_is_acquired = z3::mk_or(zOr2);
        auto prop3 = z3::implies(lock_is_needed, lock_is_acquired);
        final_ret.push_back(prop3);

        return z3::mk_and(final_ret);
    }
}

int main()
{
    try
    {
        SelfppCore::SMVerifier ver(3, "node_dependent");

        z3::expr_vector startTypes(ver.get_context());
        z3::expr_vector earlyDecisionTypes(ver.get_context());
        startTypes.push_back(ver.get_type("Need"));
        startTypes.push_back(ver.get_type("NoNeed"));
        earlyDecisionTypes.push_back(ver.get_type("Enter"));
        earlyDecisionTypes.push_back(ver.get_type("NoEnter"));
        
        std::cout << "Adding transitions" << std::endl;
        ver.add_transitions(read_from_transitions_file("transitions.txt", 1));
        
        std::cout << "Asserting protocol" << std::endl;
        ver.assert_protocol(distributed_locking, 1, startTypes, z3::expr_vector(ver.get_context()), earlyDecisionTypes);

        std::cout << "Verifying" << std::endl;
        ver.verify();

        ver.remove_transitions();
    }
    catch (z3::exception & ex) {
        std::cout << "unexpected error: " << ex << std::endl;
    }
    Z3_finalize_memory();

    return 0;
}
