#!/bin/bash
PROJECT_DIR="/proj/ai-protocol-PG0/yujie/self-play-protocol/MCTS"
ROUNDS=3
PLAYERS=3
METHOD="2earlydecision_scratch"
# Versions you want to launch
cd "$PROJECT_DIR"


for v in {10..19}; do
  /users/huiyujie/.pyenv/shims/python main.py \
    --players $PLAYERS \
    --round $ROUNDS \
    --protocol primary_backup \
    --model_type transformer \
    --fix 1 \
    --pre_train 10 \
    --interval 5 \
    --save_dir "../chkpt/pb_"$ROUNDS"n_"$PLAYERS"r_"$METHOD"_v$v" \
    > "../logs/pb_"$ROUNDS"n_"$PLAYERS"r_"$METHOD"_v$v.log" 2>&1 &
done