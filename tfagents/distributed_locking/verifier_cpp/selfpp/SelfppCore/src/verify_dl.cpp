#include <argp.h>
#include <iostream>
#include <stdarg.h>
#include <stdlib.h>

#include "verifier.h"

namespace
{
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
        ver.add_transitions(ver.read_from_transitions_file(g_transition_file, 1));
        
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
