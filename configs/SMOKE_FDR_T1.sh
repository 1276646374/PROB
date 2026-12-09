#!/usr/bin/env bash
# Stage-2 short train: PROB t1 + --use_fdr (stability check)
# Note: pretrain ckpt is epoch 40 → code sets start_epoch=41; use --epochs 42 to run 1 epoch.
set -x
EXP_DIR=exps/MOWODB/PROB/t1_fdr_smoke

python -u main_open_world.py \
  --output_dir "${EXP_DIR}" \
  --dataset TOWOD --PREV_INTRODUCED_CLS 0 --CUR_INTRODUCED_CLS 20 \
  --train_set 'owod_t1_train' --test_set 'owod_all_task_test' \
  --epochs 42 --lr_drop 100 \
  --model_type 'prob' --obj_loss_coef 8e-4 --obj_temp 1.3 \
  --use_fdr --reg_max 32 --reg_scale 4.0 --fgl_loss_coef 0.15 \
  --pretrain exps/MOWODB/PROB/t1/checkpoint0040.pth \
  --batch_size 2 --accumulation_steps 2 --num_workers 2 \
  --wandb_project '' \
  ${@:1}
