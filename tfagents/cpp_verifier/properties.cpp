#include "properties.h"
#include <iostream>
#include "verifier.h"
z3::expr distributed_locking(z3::expr_vector start_states, z3::expr_vector end_states,
                             std::vector<z3::expr_vector> all_decisions,
                             std::vector<std::vector<z3::expr_vector>> all_messages, SMVerifier& ver) {
    z3::context& context = ver.get_context();
    int num_nodes = ver.get_num_nodes();
    z3::expr_vector final_ret(context);

    // There are not 2 nodes enter CS at the same time
    z3::expr_vector prop1(context);
    for (int i = 0; i < num_nodes; ++i) {
        for (int j = 0; j < num_nodes; ++j) {
            if (i != j) {
                prop1.push_back(
                    z3::implies(end_states[i] == ver.get_type("Enter"), end_states[j] != ver.get_type("Enter")));
            }
        }
    }
    final_ret.push_back(z3::mk_and(prop1));

    // The nodes that don't need lock should not enter CS.
    z3::expr_vector prop2(context);
    for (int i = 0; i < num_nodes; ++i) {
        prop2.push_back(z3::implies(start_states[i] == ver.get_type("NoNeed"), end_states[i] != ver.get_type("Enter")));
    }
    final_ret.push_back(z3::mk_and(prop2));

    // If lock is needed, lock will be acquired by any one
    z3::expr_vector any_need(context);
    z3::expr_vector any_enter(context);
    for (int i = 0; i < num_nodes; ++i) {
        any_need.push_back(start_states[i] == ver.get_type("Need"));
        any_enter.push_back(end_states[i] == ver.get_type("Enter"));
    }
    z3::expr prop3 = z3::implies(z3::mk_or(any_need), z3::mk_or(any_enter));
    final_ret.push_back(prop3);

    return z3::mk_and(final_ret);
}

z3::expr atomic_commit(z3::expr_vector start_states, z3::expr_vector end_states,
                       std::vector<z3::expr_vector> all_decisions,
                       std::vector<std::vector<z3::expr_vector>> all_messages, SMVerifier& ver) {
    z3::context& context = ver.get_context();
    int num_nodes = ver.get_num_nodes();
    z3::expr_vector final_ret(context);

    z3::expr_vector or_expr(context);
    for (int i = 0; i < all_messages.size(); ++i) {
        for (int j = 0; j < all_messages[i].size(); ++j) {
            for (auto state : all_messages[i][j]) {
                for (auto lost_type : ver.get_lost_types()) {
                    or_expr.push_back(state == lost_type);
                }
            }
        }
    }
    z3::expr any_lost = z3::mk_or(or_expr);

    // Rule1: If there is NOT a lost message, then all local commits shoudl result in all commits
    // Any COMMIT at both rounds
    z3::expr all_local_commit = all_state(start_states, ver.get_type("LocalCommit"), context);
    z3::expr_vector reach_commit = reach_state(all_decisions, ver.get_type("Commit"), num_nodes, context);
    z3::expr prop_1 = z3::implies(!any_lost, z3::implies(all_local_commit, z3::mk_and(reach_commit)));
    final_ret.push_back(prop_1);

    // Rule2:
    // If there is NOT a lost message, then a single local abort should result in abort at all nodes
    z3::expr any_local_abort = any_state(start_states, ver.get_type("LocalAbort"), context);
    z3::expr_vector reach_abort = reach_state(all_decisions, ver.get_type("Abort"), num_nodes, context);
    z3::expr prop_2 = z3::implies(!any_lost, z3::implies(any_local_abort, z3::mk_and(reach_abort)));
    final_ret.push_back(prop_2);

    // Rule3:
    // Different nodes should not reach conflict action (COMMIT/ABORT)
    z3::expr prop3 = !(z3::mk_or(reach_commit) && z3::mk_or(reach_abort));
    final_ret.push_back(prop3);

    // Rule4:
    // If the start state is LocalAbort, none of the decision should be Commit
    z3::expr_vector and_expr(context);
    for (int i = 0; i < num_nodes; ++i) {
        and_expr.push_back(z3::implies(start_states[i] == ver.get_type("LocalAbort"), !reach_commit[i]));
    }
    z3::expr prop4 = z3::mk_and(and_expr);
    final_ret.push_back(prop4);

    // Rule5:
    // Each node comes to a maximum of one decision
    and_expr.empty();
    for (int i = 0; i < num_nodes; ++i) {
        z3::expr_vector sum_expr(context);
        for (int j = 0; j < all_decisions.size(); ++j) {
            // Does node i at round j made a decision
            z3::expr made_action =
                all_decisions[j][i] == ver.get_type("Commit") || all_decisions[j][i] == ver.get_type("Abort");
            sum_expr.push_back(z3::ite(made_action, context.int_val(1), context.int_val(0)));
        }
        and_expr.push_back(z3::sum(sum_expr) < 2);
    }
    z3::expr prop5 = z3::mk_and(and_expr);
    final_ret.push_back(prop5);

    return z3::mk_and(final_ret);
}

z3::expr atomic_commit_protocol_constraints(std::vector<z3::expr_vector> all_decisions,
                                            std::vector<std::vector<z3::expr_vector>> all_messages, SMVerifier& ver) {
    z3::context& context = ver.get_context();
    int num_nodes = ver.get_num_nodes();
    z3::expr_vector final_ret(context);

    // No Recovery
    // If a node losses a message, all messages from that node must be lost
    z3::expr_vector and_expr(context);
    for (int i = 0; i < num_nodes; ++i) {
        // Any lost message receive from node j to node i at round 1
        z3::expr_vector any_lost_r1(context);
        // All messages receive from node j to all other nodes should be lost at round 2
        z3::expr_vector all_lost_r2(context);
        for (int j = 0; j < num_nodes; ++j) {
            if (i != j) {
                any_lost_r1.push_back(all_messages[0][i][j] == ver.get_type("Lost_R1"));
                all_lost_r2.push_back(all_messages[1][i][j] == ver.get_type("Lost_R2"));
            }
        }
        and_expr.push_back(z3::implies(z3::mk_or(any_lost_r1), z3::mk_and(all_lost_r2)));
    }
    final_ret.push_back(z3::mk_and(and_expr));

    /* TODO */
    // Exceptions for impossible states
    // If there is no lost at 1st round, it's impossible that one node COMMIT/ABORT and another node DoNothing
    // This constraint is used to filter out some impossible states at 2nd ronud.
}

z3::expr any_state(z3::expr_vector states, z3::expr target, z3::context& context) {
    z3::expr_vector or_expr(context);
    for (auto state : states) {
        or_expr.push_back(state == target);
    }
    return z3::mk_or(or_expr);
}

z3::expr all_state(z3::expr_vector states, z3::expr target, z3::context& context) {
    z3::expr_vector and_expr(context);
    for (auto state : states) {
        and_expr.push_back(state == target);
    }
    return z3::mk_and(and_expr);
}

z3::expr_vector reach_state(std::vector<z3::expr_vector> all_decisions, z3::expr target, int num_nodes,
                            z3::context& context) {
    z3::expr_vector reach(context);
    for (int i = 0; i < num_nodes; ++i) {
        z3::expr_vector or_expr(context);
        for (int j = 0; j < all_decisions.size(); ++j) {
            or_expr.push_back(all_decisions[j][i] == target);
        }
        reach.push_back(z3::mk_or(or_expr));
    }

    return reach;
}