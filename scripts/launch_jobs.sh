#!/bin/bash
PROJECT_DIR="/proj/ai-protocol-PG0/yujie/self-play-protocol/MCTS"
METHOD="prefix"
PYTHON="/users/huiyujie/.pyenv/shims/python"
VERSIONS=$(seq 0 9)
CURRICULUM="prefix"

cd "$PROJECT_DIR"

launch_job() {
  local name="$1"
  local protocol="$2"
  local players="$3"
  local rounds="$4"

  for v in $VERSIONS; do
    local save_dir="../chkpt/${name}_${METHOD}_v${v}"
    local log_file="../logs/${name}_${METHOD}_v${v}.log"

    "$PYTHON" main.py \
      --players "$players" \
      --rounds "$rounds" \
      --protocol "$protocol" \
      --model_type transformer \
      --fix 1 \
      --pre_train 10 \
      --interval 5 \
      --curriculum "$CURRICULUM" \
      --save_dir "$save_dir" \
      > "$log_file" 2>&1 &
  done
}

launch_job "pb_3n_2r" "primary_backup" 3 2
launch_job "ac_3n_2r" "atomic_commit" 3 2
launch_job "pb_4n_2r" "primary_backup" 4 2
