#!/usr/bin/env bash
# One extra T2_ft OCBC point: milder gamma 0.25 on the LQC checkpoint.
set -euo pipefail
set -x

OUT=exps/MOWODB/PROB_FDR_LQC/eval_gamma_t2/lqc_g0.25
CKPT=exps/MOWODB/PROB_FDR_LQC/t2_ft/checkpoint0110.pth
test -f "${CKPT}"
mkdir -p "${OUT}"

python -u main_open_world.py \
  --output_dir "${OUT}" \
  --dataset TOWOD --PREV_INTRODUCED_CLS 20 --CUR_INTRODUCED_CLS 20 \
  --train_set 'owod_t1_train' --test_set 'owod_all_task_test' \
  --epochs 1 --model_type 'prob' --obj_loss_coef 8e-4 --obj_temp 1.3 \
  --pretrain "${CKPT}" --eval --wandb_project '' \
  --batch_size 3 --num_workers 2 \
  --use_fdr --reg_max 32 --reg_scale 4.0 --fgl_loss_coef 0.15 \
  --box_quality_gate --box_quality_mode entropy --box_quality_gamma 0.25 --box_quality_fusion objcond

echo "[eval done] lqc_g0.25"
