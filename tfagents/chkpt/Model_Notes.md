# Model Notes
## Atomic commit
- dqn_3p_v2.3: oldest correct model for 3-node case, a process can commit/abort twice, no encoded history.
- dqn_3p_strict_v0.2: stricter rules (cannot commit/abort twice), no encoded history.
- dqn_3p_strict_encode_v0.0: stricter rules and encode history.
- dqn_5p_strict_v1.0: 5-node case, stricter rules, no encoded history.
- dqn_7p_strict_v0.0: 7-node, stricter rules, no encoded history.
- dqn_9p_strict_v0.0/.2/.3: 9-node, stricter rules, no encoded history.
## Primary Backup
- pb_3p_v3.1: history encoded, 3-node.