#!/usr/bin/env bash
# 2-epoch smoke: match paper-ish effective batch on 2 GPUs without wandb.
# Official: batch_size=5 x 4 GPUs ≈ 20; here: 3 x 2 GPUs x accum 4 = 24.
set -euo pipefail
cd "$(dirname "$0")/.."

EXP_DIR=exps/smoke_2ep
PY="${PY:-/root/miniconda3/envs/prob/bin/python}"
NPROC="${NPROC:-2}"
MASTER_PORT="${MASTER_PORT:-29521}"
PY_ARGS=${@:1}

mkdir -p "${EXP_DIR}" logs
rm -f logs/smoke_2ep.log

GPUS_PER_NODE="${NPROC}" MASTER_PORT="${MASTER_PORT}" "$PY" ./tools/launch.py \
    --nnodes 1 \
    --node_rank 0 \
    --master_addr 127.0.0.1 \
    --master_port "${MASTER_PORT}" \
    --nproc_per_node "${NPROC}" \
    "$PY" -u main_open_world.py \
    --output_dir "${EXP_DIR}" \
    --dataset TOWOD --PREV_INTRODUCED_CLS 0 --CUR_INTRODUCED_CLS 20 \
    --train_set owod_t1_train --test_set owod_all_task_test \
    --epochs 2 --eval_every 10 --model_type prob \
    --obj_loss_coef 8e-4 --obj_temp 1.3 \
    --batch_size 3 --accumulation_steps 4 --num_workers 2 \
    --wandb_project '' --wandb_name '' \
    ${PY_ARGS} 2>&1 | tee logs/smoke_2ep.log
