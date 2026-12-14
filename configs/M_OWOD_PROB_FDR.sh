#!/usr/bin/env bash
# M-OWOD t1(+optional later tasks) with FDR only (does NOT replace M_OWOD_BENCHMARK.sh)
# Stage-4 experiment B entry. Extra args: ${@:1}
# Note: running this file starts from t1; for t2-only use configs/M_OWOD_PROB_FDR_T2.sh
set -x
EXP_DIR=exps/MOWODB/PROB_FDR
WANDB_NAME=PROB_FDR_V1

python -u main_open_world.py \
  --output_dir "${EXP_DIR}/t1" --dataset TOWOD \
  --PREV_INTRODUCED_CLS 0 --CUR_INTRODUCED_CLS 20 \
  --train_set 'owod_t1_train' --test_set 'owod_all_task_test' \
  --epochs 41 --model_type 'prob' --obj_loss_coef 8e-4 --obj_temp 1.3 \
  --use_fdr --reg_max 32 --reg_scale 4.0 --fgl_loss_coef 0.15 \
  --wandb_name "${WANDB_NAME}_t1" \
  --exemplar_replay_selection --exemplar_replay_max_length 850 \
  --exemplar_replay_dir ${WANDB_NAME} --exemplar_replay_cur_file "learned_owod_t1_ft.txt" \
  --batch_size 3 --accumulation_steps 4 --num_workers 2 \
  --wandb_project '' \
  ${@:1}

# t2 incremental (also available standalone: M_OWOD_PROB_FDR_T2.sh)
python -u main_open_world.py \
  --output_dir "${EXP_DIR}/t2" --dataset TOWOD \
  --PREV_INTRODUCED_CLS 20 --CUR_INTRODUCED_CLS 20 \
  --train_set 'owod_t2_train' --test_set 'owod_all_task_test' \
  --epochs 51 --model_type 'prob' --obj_loss_coef 8e-4 --obj_temp 1.3 \
  --freeze_prob_model \
  --use_fdr --reg_max 32 --reg_scale 4.0 --fgl_loss_coef 0.15 \
  --wandb_name "${WANDB_NAME}_t2" \
  --exemplar_replay_selection --exemplar_replay_max_length 1743 \
  --exemplar_replay_dir ${WANDB_NAME} \
  --exemplar_replay_prev_file "learned_owod_t1_ft.txt" \
  --exemplar_replay_cur_file "learned_owod_t2_ft.txt" \
  --pretrain "${EXP_DIR}/t1/checkpoint0040.pth" --lr 2e-5 \
  --batch_size 3 --accumulation_steps 4 --num_workers 2 \
  --wandb_project '' \
  ${@:1}
