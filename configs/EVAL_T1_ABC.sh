#!/usr/bin/env bash
# Stage-4 t1 formal eval for A/B/C (one task only). Extra args: ${@:1}
# Note: B/C smoke ckpts are 1-epoch FDR fine-tunes — provisional.
set -euo pipefail
set -x

eval_one () {
  local name="$1"; shift
  local ckpt="$1"; shift
  local out="$1"; shift
  python -u main_open_world.py \
    --output_dir "${out}" \
    --dataset TOWOD --PREV_INTRODUCED_CLS 0 --CUR_INTRODUCED_CLS 20 \
    --train_set 'owod_t1_train' --test_set 'owod_all_task_test' \
    --epochs 41 --model_type 'prob' --obj_loss_coef 8e-4 --obj_temp 1.3 \
    --pretrain "${ckpt}" --eval --wandb_project '' \
    "$@"
  echo "[eval done] ${name} -> ${out}"
}

# A baseline
eval_one A exps/MOWODB/PROB/t1/checkpoint0040.pth exps/MOWODB/PROB/compare_abc/eval_A

# B FDR
eval_one B exps/MOWODB/PROB/t1_fdr_smoke/checkpoint0041.pth exps/MOWODB/PROB/compare_abc/eval_B \
  --use_fdr --reg_max 32 --reg_scale 4.0 --fgl_loss_coef 0.15

# C FDR+GO-LSD
eval_one C exps/MOWODB/PROB/t1_fdr_golsd_smoke/checkpoint0042.pth exps/MOWODB/PROB/compare_abc/eval_C \
  --use_fdr --reg_max 32 --reg_scale 4.0 --fgl_loss_coef 0.15 \
  --use_golsd --golsd_temp 5.0 --ddf_loss_coef 1.5
