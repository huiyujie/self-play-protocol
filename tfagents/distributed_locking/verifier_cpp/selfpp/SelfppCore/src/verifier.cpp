#include "verifier.h"

#include <cstdlib> // rand
#include <fstream>
#include <iostream>
#include <set>

namespace
{
    std::set<int> get_random_N_elements(int N, int size)
    {
        std::set<int> ret;
        while (ret.size() < N)
        {
            ret.insert(rand() % size);
        }
        return ret;
    }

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

    std::pair<z3::sort, z3::expr_vector> make_enum_sort(const std::vector<std::string> &states, z3::context &ctx, const std::string &name)
    {
        const char *enum_names[states.size()];
        for (size_t i = 0; i < states.size(); i++)
        {
            enum_names[i] = states[i].c_str();
        }
        z3::func_decl_vector enum_consts(ctx);
        z3::func_decl_vector enum_testers(ctx);
        z3::sort s = ctx.enumeration_sort(name.c_str(), 4, enum_names, enum_consts, enum_testers);
        z3::expr_vector sv(ctx);
        for (int i = 0; i < 4; i++)
        {
            sv.push_back(enum_consts[i]());
        }

        return std::make_pair(s, sv);
    }

    z3::expr int_const(z3::context &ctx, int n)
    {
        return ctx.constant(ctx.int_symbol(n), ctx.int_sort());
    }

    //==============================Callback function for properties=================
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
    //==============================================================================

    std::unordered_map<std::string, SelfppCore::PropertyFn> g_propertyFnMapping{{"distributed_locking", distributed_locking}};
    std::unordered_map<std::string, SelfppCore::ProtocolConstraintFn> g_protoContraintFnMapping{};
}

namespace SelfppCore
{
    TransitionInput::TransitionInput(const std::vector<std::string> &_combs, const std::string &_edge, int _id)
        : combs(_combs)
        , edge(_edge)
        , id(_id)
    {
    }

    TransitionInfo::TransitionInfo(z3::context &ctx)
        : id(0)
        , comb(z3::expr_vector(ctx))
        , edge(z3::expr(ctx))
    {
    }

    SMVerifier::SMVerifier(const std::vector<std::string> &states, int numNode, const std::string &mode)
        : mNumNode(numNode)
        , mMode(mode != "node_independent" ? 1 : 0)
        , mContext(z3::context())
        , mSolver(z3::solver(mContext))
        , mStateType(z3::sort(mContext))
        , mConstrains(z3::expr_vector(mContext))
        , mVerifierStates(z3::expr_vector(mContext))
        , mLostTypes(z3::expr_vector(mContext))
        , mStartTypes(z3::expr_vector(mContext))
        , mEarlyDecisionTypes(z3::expr_vector(mContext))
        , mNumPhases(0)
    {
        auto p = make_enum_sort(states, mContext, "State");
        mStateType = p.first;
        mVerifierStates = p.second;

        build_state_mapping(states);
    }

    // SMVerifier::~SMVerifier()
    // {
    //     // Z3_finalize_memory();
    // }

    std::vector<TransitionInputPtr> SMVerifier::read_from_transitions_file(const std::string &path, int mode)
    {
        std::vector<TransitionInputPtr> transitions;
        std::unordered_map<std::string, std::string> &state_mapping = get_value_name_mapping();

        std::ifstream file(path);
        std::string str;
        while (std::getline(file, str))
        {
            auto edge = split_string(str, ':');
            auto inputs = split_string(edge[0], ',');
            std::vector<std::string> comb;
            int id = 0;
            if (mode == 0)
            {
                for (const auto &it : inputs)
                {
                    comb.push_back(state_mapping[it]);
                }
            }
            else
            {
                id = std::stoi(inputs[0]);
                for (int i = 1; i < inputs.size(); i++)
                {
                    comb.push_back(state_mapping[inputs[i]]);
                }
            }
            int fk = std::stoi(edge[1]);
            auto e = state_mapping[std::to_string(fk)];
            auto transition = std::make_shared<TransitionInput>(comb, e, id);
            transitions.push_back(transition);
        }

        return transitions;
    }

    void SMVerifier::add_transitions(const std::vector<TransitionInputPtr> &transitions)
    {
        std::cout << "Using transitions with mode " << mMode << std::endl;
        for(const auto &it : transitions)
        {
            auto tinfo = std::make_shared<TransitionInfo>(mContext);
            for (const auto &s : it->combs)
            {
                tinfo->comb.push_back(this->get_type(s));
            }
            tinfo->edge = this->get_type(it->edge);
            if (mMode > 0)
            {
                tinfo->id = it->id;
            }
            mTransitions.push_back(tinfo);
        }
    }

    void SMVerifier::remove_transitions()
    {
        mTransitions.clear();
    }

    void SMVerifier::assert_protocol(const std::string &propertyFnName,
                                     int phases,
                                     const std::vector<std::string> &startTypes,
                                     const std::vector<std::string> &lostTypes,
                                     const std::vector<std::string> &earlyDecisionTypes,
                                     const std::string &protoConstraintFnName)
    {
        PropertyFn properties = get_property_fn(propertyFnName);
        mNumPhases = phases;
        mStartTypes = convert_to_z3vector(startTypes);
        mLostTypes = convert_to_z3vector(lostTypes);
        mEarlyDecisionTypes = convert_to_z3vector(earlyDecisionTypes);
        ProtocolConstraintFn protocolConstraints = get_proto_contraint_fn(protoConstraintFnName);

        z3::expr_vector start(mContext);
        for (int i = 0; i < mNumNode; i++)
        {
            std::stringstream xName;
            xName << "s_n" << i;
            start.push_back(mContext.constant(xName.str().c_str(), mStateType));
        }

        z3::expr_vector zAnd1(mContext);
        for (unsigned i = 0; i < start.size(); i++)
        {
            auto s = start[i];

            z3::expr_vector zOr1(mContext);
            for (unsigned j = 0; j < mStartTypes.size(); j++)
            {
                auto t = mStartTypes[j];
                z3::expr conjecture = s == t;
                zOr1.push_back(conjecture);
            }
            zAnd1.push_back(z3::mk_or(zOr1));
        }
        mConstrains.push_back(z3::mk_and(zAnd1));

        z3::expr_vector one_input(mContext);
        for (int i = 0; i < start.size(); i++) {
            auto s = start[i];
            z3::expr conj = s == mStartTypes[0];
            one_input.push_back(conj);
        }
        mConstrains.push_back(!z3::mk_and(one_input));

        std::vector<z3::expr_vector> currMessages;
        z3::expr_vector currDecisions = start;
        std::vector<std::vector<z3::expr_vector>> allMessages;
        std::vector<z3::expr_vector> allDecisions;

        std::vector<z3::expr_vector> outStates;
        for (int j = 0; j < mNumNode; j++)
        {
            z3::expr_vector outState(mContext);
            for (int i = 0; i < mNumNode; i++)
            {
                std::stringstream xName;
                xName << "m0n" << j << "s" << i;
                outState.push_back(mContext.constant(xName.str().c_str(), mStateType));
            }
            outStates.push_back(outState);
        }

        for (int n_i = 0; n_i < mNumNode; n_i++)
        {
            for (int n_j = 0; n_j < mNumNode; n_j++)
            {
                z3::expr conjecture(mContext);
                if (n_i != n_j)
                {
                    if (mLostTypes.size() > 0)
                    {
                        z3::expr_vector zOr2(mContext);
                        zOr2.push_back(outStates[n_j][n_i] == start[n_i]);
                        zOr2.push_back(outStates[n_j][n_i] == mLostTypes[0]);
                        conjecture = z3::mk_or(zOr2);
                    }
                    else
                    {
                        conjecture = outStates[n_j][n_i] == start[n_i];
                    }
                }
                else
                {
                    conjecture = outStates[n_j][n_i] == start[n_i];
                }
                mConstrains.push_back(conjecture);
            }
        }

        currMessages = outStates;
        allMessages.push_back(currMessages);

        for (int pn = 0; pn < phases - 1; pn++)
        {
            allDecisions.push_back(currDecisions);
            auto p = this->phase(currMessages, pn);
            currMessages = p.first;
            currDecisions = p.second;
            allMessages.push_back(currMessages);
        }
        allDecisions.push_back(currDecisions);

        /* The final output state of each node based on the states in the final phase
         */
        z3::expr_vector end_states(mContext);
        for (int i = 0; i < mNumNode; i++)
        {
            std::stringstream xName;
            xName << "f_n" << i;
            end_states.push_back(mContext.constant(xName.str().c_str(), mStateType));
        }

        for (int i = 0; i < end_states.size(); i++)
        {
            if (i >= currMessages.size())
            {
                break;
            }

            auto curr_message = currMessages[i];
            auto end_state = end_states[i];
            z3::expr nid(mContext);
            if (mMode == 1)
            {
                std::stringstream xName;
                xName << "f_nid" << i;
                nid = mContext.int_const(xName.str().c_str());
                mConstrains.push_back(nid == i);
            }

            for (int j = 0; j < mTransitions.size(); j++)
            {
                auto t = mTransitions[j];
                if (mMode == 0)
                {
                    z3::expr_vector zAnd1(mContext);
                    z3::expr_vector zAnd2(mContext);
                    for (int u_i = 0; u_i < curr_message.size(); u_i++)
                    {
                        if (u_i >= t->comb.size())
                        {
                            break;
                        }
                        auto u = t->comb[u_i];
                        auto v = curr_message[u_i];
                        zAnd1.push_back(u == v);
                    }
                    zAnd2.push_back(end_state == t->edge);

                    mConstrains.push_back(z3::implies(z3::mk_and(zAnd1), z3::mk_and(zAnd2)));
                }
                else
                {
                    z3::expr_vector zAnd1(mContext);
                    z3::expr_vector zAnd2(mContext);
                    zAnd1.push_back(t->id == nid);
                    for (int u_i = 0; u_i < curr_message.size(); u_i++)
                    {
                        if (u_i >= t->comb.size())
                        {
                            break;
                        }
                        auto u = t->comb[u_i];
                        auto v = curr_message[u_i];
                        zAnd1.push_back(u == v);
                    }
                    zAnd2.push_back(end_state == t->edge);

                    mConstrains.push_back(z3::implies(z3::mk_and(zAnd1), z3::mk_and(zAnd2)));
                }
            }
        }

        allDecisions.push_back(end_states);
        mSolver.add(z3::mk_and(mConstrains));
        if (protocolConstraints)
        {
            mSolver.add(protocolConstraints(allDecisions, allMessages, *this));
        }
        if (properties)
        {
            mSolver.add(!properties(start, end_states, allDecisions, allMessages, *this));
        }
    }

    bool SMVerifier::verify()
    {
        std::cout << "Checking model! This might take awhile..." << std::endl;
        auto result = mSolver.check();
        if (result == z3::sat)
        {
            std::cout << "system is sat, so there ARE inputs that violate correctness:" << std::endl;
            auto m = mSolver.get_model();
            this->print_model(m);

            std::cout << "protocol is INCORRECT" << std::endl;
            std::cout << "Solver statistics:" << std::endl;
            std::cout << mSolver.statistics() << std::endl;
            return false;
        }
        else if (result == z3::unsat)
        {
            std::cout << "system is unsat, so there are no inputs that violate correctness" << std::endl;
            std::cout << "protocol is CORRECT" << std::endl;
            std::cout << "Solver statistics:" << std::endl;
            std::cout << mSolver.statistics() << std::endl;
            return true;
        }
        else
        {
            std::cout << "unknown solution: couldn't identify whether there was a solution" << std::endl;
            std::cout << "Solver statistics:" << std::endl;
            std::cout << mSolver.statistics() << std::endl;
            return false;
        }
    }

    bool SMVerifier::verify_nolog()
    {
        auto result = mSolver.check();
        if (result == z3::sat)
        {
            return false;
        }
        else if (result == z3::unsat)
        {
            return true;
        }
        else
        {
            std::cout << "unknown solution: couldn't identify whether there was a solution" << std::endl;
            std::cout << "Solver statistics:" << std::endl;
            std::cout << mSolver.statistics() << std::endl;
            return false;
        }
    }

    void SMVerifier::dump_models(int num_limit_models)
    {
        int num_models = 0;
        while (num_models < num_limit_models && mSolver.check() == z3::sat)
        {
            auto m = mSolver.get_model();
            num_models += 1;
            std::cout << "=========== Model " << num_models << " ================" << std::endl;
            this->print_model(m);
            std::cout << "================END Model " << num_models << "===================" << std::endl;

            // Create a new constraint blocks the current model
            z3::expr_vector block(mContext);
            for (unsigned i = 0; i < m.size(); i++)
            {
                z3::func_decl d = m[i];
                if (d.arity() > 0)
                {
                    throw z3::exception("uninterpreted functions are not supported");
                }

                // Create a constant from declaration
                auto c = d();
                if (c.is_array() || c.get_sort().sort_kind() == Z3_UNINTERPRETED_SORT)
                {
                    throw z3::exception("arrays and uninterpreted sorts are not supported");
                }
                block.push_back(c != m.get_const_interp(d));
            }
            mSolver.add(z3::mk_or(block));
        }
        std::cout << "Total models: " << num_models << std::endl;
        std::cout << "Solver statistics:" << std::endl;
        std::cout << mSolver.statistics() << std::endl;
    }

    void SMVerifier::get_models_with_random_constraint(int num_limit_models)
    {
        int num_models = 0;
        mExistingModels.clear();
        while (num_models < num_limit_models && mSolver.check() == z3::sat)
        {
            auto m = mSolver.get_model();
            mExistingModels.push_back(m);
            num_models += 1;

            // Create a new constraint blocks the current model
            z3::expr_vector block(mContext);
            std::set<int> random_index = get_random_N_elements(m.size() / 2, m.size());
            for (int i : random_index)
            {
                z3::func_decl d = m[i];
                if (d.arity() > 0)
                {
                    throw z3::exception("uninterpreted functions are not supported");
                }

                // Create a constant from declaration
                auto c = d();
                if (c.is_array() || c.get_sort().sort_kind() == Z3_UNINTERPRETED_SORT)
                {
                    throw z3::exception("arrays and uninterpreted sorts are not supported");
                }
                block.push_back(c != m.get_const_interp(d));
            }
            mSolver.add(z3::mk_or(block));
        }
    }

    z3::expr SMVerifier::get_type(const std::string &name)
    {
        if (mNameValueMapping.find(name) != mNameValueMapping.end())
        {
            int index = mNameValueMapping[name];
            return mVerifierStates[index];
        }
        else
        {
            std::cerr << "Unknown name: " << name << std::endl;
            return z3::expr(mContext);
        }
    }

    std::unordered_map<std::string, std::string>& SMVerifier::get_value_name_mapping()
    {
        return mValueNameMapping;
    }

    z3::context& SMVerifier::get_context()
    {
        return mContext;
    }

    int SMVerifier::get_num_nodes() const
    {
        return mNumNode;
    }

    std::pair<std::vector<z3::expr_vector>, z3::expr_vector>
    SMVerifier::phase(std::vector<z3::expr_vector> inStates, int n)
    {
        /* decision portion
         * we map [[state], [state], ..., [state]] -> [state]
         * ie, each node makes its decision based on the transitions
         */
        z3::expr_vector decision_states(mContext);
        for (int i = 0; i < mNumNode; i++)
        {
            std::stringstream xName;
            xName << "d" << n << "n" << i;
            decision_states.push_back(mContext.constant(xName.str().c_str(), mStateType));
        }

        for (int i = 0; i < decision_states.size(); i++)
        {
            if (i >= inStates.size())
            {
                break;
            }

            auto in_state = inStates[i];
            auto decision_state = decision_states[i];

            if (mMode == 1)
            {
                std::stringstream xName;
                xName << "n" << n << "_nid" << i;
                auto nid = mContext.int_const(xName.str().c_str());
                mConstrains.push_back(nid == i);
            }

            for (int j = 0; j < mTransitions.size(); j++)
            {
                auto t = mTransitions[i];
                if (mMode == 0)
                {
                    z3::expr_vector zAnd1(mContext);
                    z3::expr_vector zAnd2(mContext);
                    for (int u_i = 0; u_i < in_state.size(); u_i++)
                    {
                        if (u_i >= t->comb.size())
                        {
                            break;
                        }
                        auto u = t->comb[u_i];
                        auto v = in_state[u_i];
                        zAnd1.push_back(u == v);
                    }
                    zAnd2.push_back(decision_state == t->edge);

                    mConstrains.push_back(z3::implies(z3::mk_and(zAnd1), z3::mk_and(zAnd2)));
                }
                else
                {
                    z3::expr_vector zAnd1(mContext);
                    z3::expr_vector zAnd2(mContext);
                    zAnd1.push_back(t->id == int_const(mContext, i));

                    for (int u_i = 0; u_i < in_state.size(); u_i++)
                    {
                        if (u_i >= t->comb.size())
                        {
                            break;
                        }
                        auto u = t->comb[u_i];
                        auto v = in_state[u_i];
                        zAnd1.push_back(u == v);
                    }
                    zAnd2.push_back(decision_state == t->edge);

                    mConstrains.push_back(z3::implies(z3::mk_and(zAnd1), z3::mk_and(zAnd2)));
                }
            }
        }

        /* messaging portion
         * disperse the decisions back to all of the nodes,
         * adding the possibility of a lost message for peers
         */
        std::vector<z3::expr_vector> out_states;
        for (int j = 0; j < mNumNode; j++)
        {
            z3::expr_vector v(mContext);
            for (int i = 0; i < mNumNode; i++)
            {
                std::stringstream xName;
                xName << "m" << n + 1 << "n" << j << "s" << i;
                v.push_back(mContext.constant(xName.str().c_str(), mStateType));
            }
            out_states.push_back(v);
        }

        for (int n_i = 0; n_i < mNumNode; n_i++)
        {
            for (int n_j = 0; n_j < mNumNode; n_j++)
            {
                z3::expr conjecture(mContext);
                if (n_i != n_j)
                {
                    if (mLostTypes.size() > 0)
                    {
                        z3::expr_vector zOr2(mContext);
                        zOr2.push_back(out_states[n_j][n_i] == decision_states[n_i]);
                        zOr2.push_back(out_states[n_j][n_i] == mLostTypes[n + 1]);
                        conjecture = z3::mk_or(zOr2);
                    }
                    else
                    {
                        conjecture = out_states[n_j][n_i] == decision_states[n_i];
                    }
                }
                else
                {
                    conjecture = out_states[n_j][n_i] == decision_states[n_i];
                }
                mConstrains.push_back(conjecture);
            }
        }

        return std::make_pair(out_states, decision_states);
    }

    void SMVerifier::dump_variables(std::unordered_map<std::string, int> ks, z3::expr_vector vs)
    {
        z3::expr_vector starting(mContext);
        for (int i = 0; i < mNumNode; i++)
        {
            std::stringstream xName;
            xName << "s_n" << i;
            int index = ks[xName.str()];
            starting.push_back(vs[index]);
        }

        std::cout << "" << std::endl;
        std::cout << "Starting states:" << std::endl;
        dump_vector(starting);
        std::cout << "" << std::endl;

        z3::expr_vector ending(mContext);
        for (int i = 0; i < mNumNode; i++)
        {
            std::stringstream xName;
            xName << "f_n" << i;
            int index = ks[xName.str()];
            ending.push_back(vs[index]);
        }

        z3::expr_vector decisions(mContext);
        for (int p = 0; p < mNumPhases - 1; p++)
        {
            for (int n = 0; n < mNumNode; n++)
            {
                std::stringstream xName;
                xName << "d" << p << "n" << n;
                int index = ks[xName.str()];
                decisions.push_back(vs[index]);
            }
        }

        z3::expr_vector messages(mContext);
        for (int p = 0; p < mNumPhases; p++)
        {
            for (int n = 0; n < mNumNode; n++)
            {
                for (int s = 0; s < mNumNode; s++)
                {
                    std::stringstream xName;
                    xName << "m" << p << "n" << n;
                    int index = ks[xName.str()];
                    messages.push_back(vs[index]);
                }
            }
        }

        for (int i = 0; i < mNumPhases; i++)
        {
            std::cout << "===============================" << std::endl;
            std::cout << "        phase " << i+1 << std::endl ;
            std::cout << "===============================" << std::endl;
            std::cout << "message exchange:" << std::endl;

            if (messages.size() > 0)
            {
                std::cout << messages[i] << std::endl;
            }

            if (i < decisions.size())
            {
                std::cout << "decision:" << std::endl;
                std::cout << decisions[i] << std::endl;
            }
            else
            {
                std::cout << "Final decision:" << std::endl;
                std::cout << ending << std::endl;
            }
        }
        std::cout << "";
    }

    void SMVerifier::dump_vector(z3::expr_vector vs)
    {
        std::cout << "[";
        for (int i = 0; i < vs.size(); i++)
        {
            std::cout << vs[i];
            if (i < vs.size() - 1)
            {
                std::cout << ", ";
            }
        }
        std::cout << "]";
        std::cout << std::endl;
    }

    void SMVerifier::build_state_mapping(const std::vector<std::string> &states)
    {
        for (int i = 0; i < states.size(); i++)
        {
            const std::string &name = states[i];
            mNameValueMapping[name] = i;
            mValueNameMapping[std::to_string(i)] = name;
        }
    }

    z3::expr_vector SMVerifier::convert_to_z3vector(const std::vector<std::string> &v)
    {
        z3::expr_vector z3v(mContext);
        for (const auto &it : v)
        {
            z3v.push_back(get_type(it));
        }
        return z3v;
    }

    PropertyFn SMVerifier::get_property_fn(const std::string &funcName)
    {
        if (g_propertyFnMapping.find(funcName) != g_propertyFnMapping.end())
        {
            return g_propertyFnMapping[funcName];
        }
        return nullptr;
    }

    ProtocolConstraintFn SMVerifier::get_proto_contraint_fn(const std::string &funcName)
    {
        if (g_protoContraintFnMapping.find(funcName) != g_protoContraintFnMapping.end())
        {
            return g_protoContraintFnMapping[funcName];
        }
        return nullptr;
    }

    void SMVerifier::print_model(const z3::model &m)
    {
        z3::expr_vector vs(mContext);
        std::unordered_map<std::string, int> ks;

        std::cout << "[";
        for (unsigned i = 0; i < m.size(); i++)
        {
            z3::func_decl v = m[i];
            std::string name = v.name().str();
            z3::expr value = m.get_const_interp(v);
            std::cout << name << " = " << value;
            if (i < m.size() - 1)
            {
                std::cout << "," << std::endl;
            }

            vs.push_back(value);
            ks[name] = vs.size() - 1;
        }
        std::cout << "]" << std::endl;
        this->dump_variables(ks, vs);
    }

    int SMVerifier::print_existing_models(int start, bool skipFirst)
    {
        int startIndex = skipFirst ? 1 : 0;
        int num_models = 0;
        for (int i = startIndex; i < mExistingModels.size(); i++)
        {
            auto& m = mExistingModels[i];
            num_models += 1;

            std::cout << "=========== Model " << start + num_models << " ================" << std::endl;
            this->print_model(m);
            std::cout << "================END Model " << start + num_models << "===================" << std::endl;
        }

        return num_models;
    }
} // namespace SelfppCore
