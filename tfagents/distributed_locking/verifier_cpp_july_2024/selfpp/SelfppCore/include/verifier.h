#pragma once

#include <any>
#include <string>
#include <sstream>
#include <memory>
#include <vector>
#include <functional>
#include <unordered_map>

#include <z3++.h>

#include "common.h"

namespace SelfppCore
{
    class TransitionInput
    {
    public:
        TransitionInput(const std::vector<std::string> &_combs, const std::string &_edge, int _id = 0);

        const std::vector<std::string> combs;
        const std::string edge;
        int id;
    };
    using TransitionInputPtr = std::shared_ptr<TransitionInput>;

    struct TransitionInfo
    {
        explicit TransitionInfo(z3::context &ctx);
        ~TransitionInfo() = default;

        int id;
        z3::expr_vector comb;
        z3::expr edge;
    };
    using TransitionInfoPtr = std::shared_ptr<TransitionInfo>;

    // Forward declaration
    class SMVerifier;

    /* 
     * Properties of the atomic commit protocol we want to enforce.
     * start and end are lists of z3 variables of equal length.
     *
     * start is the list of z3 variables representing the initial state of the nodes
     *
     * end is the list of z3 variables representing the final state of the nodes
     *
     *
     * 1. if more than one node Enters the CS it is incorrect
     * 2. if a node that does not need the CS, Enters, it is incorrect
     * (Optional) 3. if at least one node needs the CS, but none of them
     * Enter, it is incorrect (no progress).
     */
    using PropertyFn = std::function<z3::expr(z3::expr_vector startStates,
                                               z3::expr_vector endStates,
                                               std::vector<z3::expr_vector> allDecisions,
                                               std::vector<std::vector<z3::expr_vector>> allMessages,
                                               SMVerifier &ver)>;
    
    using ProtocolConstraintFn = std::function<z3::expr(std::vector<z3::expr_vector> allDecisions,
                                                         std::vector<std::vector<z3::expr_vector>> allMessages,
                                                         SMVerifier &ver)>;

    class SMVerifier
    {
    private:
        int mNumNode;
        int mMode;
        std::vector<TransitionInfoPtr> mTransitions;
        z3::context mContext;
        z3::solver mSolver;
        z3::sort mStateType;
        z3::expr_vector mConstrains;
        z3::expr_vector mVerifierStates;
        z3::expr_vector mLostTypes;
        z3::expr_vector mStartTypes;
        z3::expr_vector mEarlyDecisionTypes;
        int mNumPhases;
        std::unordered_map<std::string, int> mNameValueMapping;
        std::unordered_map<std::string, std::string> mValueNameMapping;
        std::vector<z3::model> mExistingModels;

    public:
        SMVerifier() = delete;
        SELFPPCORE_API SMVerifier(const std::vector<std::string> &states, int numNode, const std::string &mode="node_independent");
        SELFPPCORE_API virtual ~SMVerifier() = default;

        SELFPPCORE_API std::vector<TransitionInputPtr> read_from_transitions_file(const std::string &path, int mode = 0);

        /* Adds the transition list into the verifier.
         * transitions is of the form:
         *
         * [
         *      [["NoNeed", ..., "NoNeed"], "Enter"],
         *      [["Need", ..., "Need"], "NoEnter"],
         * ]
         * 
         * Where the state names are the names of the enum values
         * originally provided to the verifier.
         */
        SELFPPCORE_API void add_transitions(const std::vector<TransitionInputPtr> &transitions);

        SELFPPCORE_API void remove_transitions();

        /* Pass in the conditions for the protocol to be correct.
         *
         * Asserts the condition returned by the properties function.
         * Pass in a function properties. This function needs to take
         * 2 lists. The starting states of the protocol will be passed
         * into the first parameter, and the final states will be passed
         * into the second parameter.
         *
         * propertyFnName: Callback function name to use
         * 
         * phases: how many phases to use, 2pc would be 2
         * 
         * returns:
         *  A z3 condition that needs to be true for the protocol to be correct
         */
        SELFPPCORE_API void assert_protocol(const std::string &propertyFnName,
                             int phases,
                             const std::vector<std::string> &startTypes,
                             const std::vector<std::string> &lostTypes,
                             const std::vector<std::string> &earlyDecisionTypes,
                             const std::string &protoConstraintFnName = "");

        /* Check the model created using z3.
         *
         * This should be the last function that is called.
         * It depends on the constraints added by the other
         * methods of this class.
         *
         * returns:
         *      true if the model is correct,
         *      false if the model is incorrect
        */
        SELFPPCORE_API bool verify();

        SELFPPCORE_API bool verify_nolog();

        /* Dump the first "M" models
         */
        SELFPPCORE_API void dump_models(int num_limit_models = 2);

        /* Get the first "M" models
         */
        SELFPPCORE_API void get_models_with_random_constraint(int num_limit_models = 100);
        
        /* Get the internal z3 type representing the state with name
         * name is the string representation of the Enum value you created the verifier with.
         */
        z3::expr get_type(const std::string &name);

        std::unordered_map<std::string, std::string>& get_value_name_mapping();

        z3::context& get_context();

        int get_num_nodes() const;

        int print_existing_models(int start, bool skipFirst = true);

    private:
        std::pair<std::vector<z3::expr_vector>, z3::expr_vector> phase(std::vector<z3::expr_vector> inStates, int n);
        void dump_variables(std::unordered_map<std::string, int> ks, z3::expr_vector vs);
        void dump_vector(z3::expr_vector vs);
        void build_state_mapping(const std::vector<std::string> &states);
        z3::expr_vector convert_to_z3vector(const std::vector<std::string> &v);
        PropertyFn get_property_fn(const std::string &funcName);
        ProtocolConstraintFn get_proto_contraint_fn(const std::string &funcName);
        void print_model(const z3::model &m);
    };
} // namespace SelfppCore
