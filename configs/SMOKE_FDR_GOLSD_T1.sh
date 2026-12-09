#!/usr/bin/env bash
# Stage-3 short train: PROB t1 + --use_fdr --use_golsd (stability check)
# Note: FDR smoke ckpt is epoch 41 → start_epoch=42; use --epochs 43 to run 1 epoch.
set -x
EXP_DIR=exps/MOWODB/PROB/t1_fdr_golsd_smoke

python -u main_open_world.py \
  --output_dir "${EXP_DIR}" \
  --dataset TOWOD --PREV_INTRODUCED_CLS 0 --CUR_INTRODUCED_CLS 20 \
  --train_set 'owod_t1_train' --test_set 'owod_all_task_test' \
  --epochs 43 --lr_drop 100 \
  --model_type 'prob' --obj_loss_coef 8e-4 --obj_temp 1.3 \
  --use_fdr --reg_max 32 --reg_scale 4.0 --fgl_loss_coef 0.15 \
  --use_golsd --golsd_temp 5.0 --ddf_loss_coef 1.5 \
  --pretrain exps/MOWODB/PROB/t1_fdr_smoke/checkpoint0041.pth \
  --batch_size 2 --accumulation_steps 2 --num_workers 2 \
  --wandb_project '' \
  ${@:1}
