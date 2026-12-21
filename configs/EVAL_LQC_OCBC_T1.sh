#!/usr/bin/env bash
# Inference-only OCBC on the isolated LQC Task-1 checkpoint.
# Same protocol as OW-DR + OCBC: entropy q, gamma 1, objcond fusion.
# Does not retrain and does not write into PROB or PROB_FDR.
set -euo pipefail
set -x

CKPT=exps/MOWODB/PROB_FDR_LQC/t1/checkpoint0040.pth
OUT=exps/MOWODB/PROB_FDR_LQC/eval_ocbc_t1
mkdir -p "${OUT}"

python -u main_open_world.py \
  --output_dir "${OUT}" \
  --dataset TOWOD --PREV_INTRODUCED_CLS 0 --CUR_INTRODUCED_CLS 20 \
  --train_set 'owod_t1_train' --test_set 'owod_all_task_test' \
  --epochs 41 --model_type 'prob' --obj_loss_coef 8e-4 --obj_temp 1.3 \
  --pretrain "${CKPT}" --eval --wandb_project '' \
  --batch_size 3 --num_workers 2 \
  --use_fdr --reg_max 32 --reg_scale 4.0 --fgl_loss_coef 0.15 \
  --box_quality_gate --box_quality_mode entropy --box_quality_gamma 1.0 \
  --box_quality_fusion objcond \
  ${@:1}

echo "[eval done] LQC T1 OCBC -> ${OUT}"
