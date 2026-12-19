#ifndef ARGPARSER_H
#define ARGPARSER_H

#include <argp.h>
#include <string>

enum class MODE { VERIFY = 1, DUMP_MODELS, DUMP_MODEL_PARALLEL };

// transition files
std::string transition_file = "transitions.txt";
// number of nodes
int num_nodes = 3;
// number of rounds
int num_rounds = 1;
// number of counterexamples
int num_ctes = 2;
// running mode
MODE run_mode = MODE::VERIFY;
// protocol
std::string protocol;
int prefix_length=3;
int examples_per_thread=1;

// https://www.gnu.org/software/libc/manual/html_node/Argp-Example-3.html
struct argp_option options[] = {
    {"path-file", 't', "STRING", 0, "Path to the transitions list"},
    {"protocol", 'p', "STRING", 0, "protocol (atomic_commit | primary_backup | distributed_locking)"},
    {"num-node", 'n', "INT", 0, "Number of nodes the model was trained for. Default is 3"},
    {"num-round", 'r', "INT", 0, "How many rounds does the model use. Default is 1"},
    {"run-mode", 'm', "INT", 0, "Running mode. Verify mode is 1, Dump model is 2. Default is 1"},
    {"num-ctes", 'd', "INT", 0, "Number of counterexamples. Default is 2"},
    { "prefix-length", 'k', "INT", 0, "Prefix length (default: 3)" },
    {"examples-per-thread", 'e', "INT", 0, "Examples per thread (default: 1)" },
    {0}};

static error_t parse_opt(int key, char *arg, struct argp_state *state) {
    switch (key) {
        case 't':
            transition_file = arg;
            break;
        case 'p':
            protocol = arg;
            break;
        case 'n':
            num_nodes = atoi(arg);
            break;
        case 'r':
            num_rounds = atoi(arg);
            break;
        case 'm':
            run_mode = MODE::VERIFY;
            break;
        case 'd':
            num_ctes = atoi(arg);
            break;
        case 'k':
            prefix_length=atoi(arg);
            break;
        case 'e':
            examples_per_thread=atoi(arg);
            break;
        default:
            return ARGP_ERR_UNKNOWN;
    }
    return 0;
}

struct argp argp_t = {options, parse_opt, 0, 0};

#endif