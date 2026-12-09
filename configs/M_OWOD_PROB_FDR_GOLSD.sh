#!/usr/bin/env bash
# M-OWOD t1 training with FDR + GO-LSD (does NOT replace M_OWOD_BENCHMARK.sh)
# Stage-4 experiment C entry. Extra args: ${@:1}
set -x
EXP_DIR=exps/MOWODB/PROB_FDR_GOLSD
WANDB_NAME=PROB_FDR_GOLSD_V1

python -u main_open_world.py \
  --output_dir "${EXP_DIR}/t1" --dataset TOWOD \
  --PREV_INTRODUCED_CLS 0 --CUR_INTRODUCED_CLS 20 \
  --train_set 'owod_t1_train' --test_set 'owod_all_task_test' \
  --epochs 41 --model_type 'prob' --obj_loss_coef 8e-4 --obj_temp 1.3 \
  --use_fdr --reg_max 32 --reg_scale 4.0 --fgl_loss_coef 0.15 \
  --use_golsd --golsd_temp 5.0 --ddf_loss_coef 1.5 \
  --wandb_name "${WANDB_NAME}_t1" \
  --exemplar_replay_selection --exemplar_replay_max_length 850 \
  --exemplar_replay_dir ${WANDB_NAME} --exemplar_replay_cur_file "learned_owod_t1_ft.txt" \
  --batch_size 2 --accumulation_steps 2 --num_workers 2 \
  --wandb_project '' \
  ${@:1}
