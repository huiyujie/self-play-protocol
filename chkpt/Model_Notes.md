# Model Notes
## Atomic commit: (Old Version)
- dqn_3p_v2.3: oldest correct model for 3-node case, a process can commit/abort twice, no encoded history.
- dqn_3p_strict_v0.2: stricter rules (cannot commit/abort twice), no encoded history.
- dqn_3p_strict_encode_v0.0: stricter rules and encode history.
- dqn_5p_strict_v1.0: 5-node case, stricter rules, no encoded history.
- dqn_7p_strict_v0.0: 7-node, stricter rules, no encoded history.
- dqn_9p_strict_v0.0/.2/.3: 9-node, stricter rules, no encoded history.
## Atomic commit: (New Version)
- ac_3p_v0.0: history encoded
## Primary Backup
- pb_3p_v3.4: history encoded, no enforcement, special results: [6,6,6] -> 1, [6,6,5] -> 1
- pb_3p_v3.6: history encoded, no enforcement, special results: only [6,6,6] -> 1
- pb_3p_v4.0: history encoded, force all 1st round to be correct
- pb_3p_v4.1: history encoded, force all 1st that include localone goes to donothing_one
- pb_3p_v4.2: history encoded, force all localone goes to donothing_one
- pb_4p_v5.2/3: history encoded, freeze actions of 2 input states in 1st round, not working
- pb_4p_v4.0: history encoded, normal training, doesn't work
- pb_4p_v5.0: history encoded, can only make decision at last round, doesn't work 