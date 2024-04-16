#include <argp.h>
#include <fstream>
#include <iostream>
#include <stdarg.h>
#include <stdlib.h>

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

    std::vector<std::any> read_from_transitions_file(SelfppCore::SMVerifier &ver, const std::string &path, int mode = 0)
    {
        std::vector<std::any> transitions;

        std::unordered_map<std::string, std::string> &state_mapping = ver.get_value_name_mapping();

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

    //====================Parse options============================
    std::string g_transition_file = "transitions.txt";
    int g_num_nodes = 3;
    int g_num_rounds = 1;

    // https://www.gnu.org/software/libc/manual/html_node/Argp-Example-3.html
    struct argp_option options[] = {
        {"path-file", 't', "STRING", 0, "Path to the transitions list"},
        {"num-node", 'n', "INT", 0, "Number of nodes the model was trained for. Default is 3"},
        {"num-round", 'r', "INT", 0, "How many rounds does the model use. Default is 1"},
        {0}};

    static error_t parse_opt(int key, char *arg, struct argp_state *state)
    {
        switch (key)
        {
        case 't':
            g_transition_file = arg;
            break;
        case 'n':
            g_num_nodes = atoi(arg);
            break;
        case 'r':
            g_num_rounds = atoi(arg);
            break;
        default:
            return ARGP_ERR_UNKNOWN;
        }
        return 0;
    }

    struct argp argp_t = {options, parse_opt, 0, 0};
    //=============================================================
}

int main(int argc, char *argv[])
{
    // Parse option
    argp_parse( &argp_t, argc, argv, 0, 0, nullptr);

    try
    {
        std::vector<std::string> states{"Enter", "NoEnter", "Need", "NoNeed"};
        SelfppCore::SMVerifier ver(states, g_num_nodes, "node_dependent");

        std::vector<std::string> startTypes{"Need", "NoNeed"};
        std::vector<std::string> earlyDecisionTypes{"Enter", "NoEnter"};
        
        std::cout << "Adding transitions" << std::endl;
        ver.add_transitions(read_from_transitions_file(ver, g_transition_file, 1));
        
        std::cout << "Asserting protocol" << std::endl;
        ver.assert_protocol("distributed_locking", g_num_rounds, startTypes, std::vector<std::string>(), earlyDecisionTypes);

        std::cout << "Verifying" << std::endl;
        ver.verify();

        ver.remove_transitions();
    }
    catch (z3::exception &ex) {
        std::cout << "unexpected error: " << ex << std::endl;
    }
    Z3_finalize_memory();

    return 0;
}
