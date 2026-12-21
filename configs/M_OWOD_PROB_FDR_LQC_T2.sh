#!/usr/bin/env bash
# LQC Task-2 incremental training. Resumes from isolated LQC Task-1.
# Same protocol as OW-DR Task-2, plus --use_lqc. Does not write PROB or PROB_FDR.
set -euo pipefail
set -x

EXP_DIR=exps/MOWODB/PROB_FDR_LQC
WANDB_NAME=PROB_FDR_LQC_V1
T1_CKPT="${EXP_DIR}/t1/checkpoint0040.pth"
T1_FT="data/OWOD/ImageSets/TOWOD/${WANDB_NAME}/learned_owod_t1_ft.txt"

test -f "${T1_CKPT}"
test -f "${T1_FT}"
mkdir -p "${EXP_DIR}/t2"

python -u main_open_world.py \
  --output_dir "${EXP_DIR}/t2" --dataset TOWOD \
  --PREV_INTRODUCED_CLS 20 --CUR_INTRODUCED_CLS 20 \
  --train_set 'owod_t2_train' --test_set 'owod_all_task_test' \
  --epochs 51 --model_type 'prob' --obj_loss_coef 8e-4 --obj_temp 1.3 \
  --freeze_prob_model \
  --use_fdr --reg_max 32 --reg_scale 4.0 --fgl_loss_coef 0.15 \
  --use_lqc --lqc_loss_coef 0.5 \
  --wandb_name "${WANDB_NAME}_t2" \
  --exemplar_replay_selection --exemplar_replay_max_length 1743 \
  --exemplar_replay_dir "${WANDB_NAME}" \
  --exemplar_replay_prev_file "learned_owod_t1_ft.txt" \
  --exemplar_replay_cur_file "learned_owod_t2_ft.txt" \
  --pretrain "${T1_CKPT}" --lr 2e-5 \
  --batch_size 3 --accumulation_steps 4 --num_workers 2 \
  --wandb_project '' \
  ${@:1}
