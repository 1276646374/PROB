#!/usr/bin/env bash
# Inference-only OCBC gamma sweep on T2_ft. Does not retrain and does not
# overwrite PROB, PROB_FDR, or existing OCBC eval dirs.
set -euo pipefail
set -x

FDR_ARGS=(--use_fdr --reg_max 32 --reg_scale 4.0 --fgl_loss_coef 0.15)

run_eval () {
  local name="$1"
  local ckpt="$2"
  local gamma="$3"
  local out="$4"
  mkdir -p "${out}"
  python -u main_open_world.py \
    --output_dir "${out}" \
    --dataset TOWOD --PREV_INTRODUCED_CLS 20 --CUR_INTRODUCED_CLS 20 \
    --train_set 'owod_t1_train' --test_set 'owod_all_task_test' \
    --epochs 1 --model_type 'prob' --obj_loss_coef 8e-4 --obj_temp 1.3 \
    --pretrain "${ckpt}" --eval --wandb_project '' \
    --batch_size 3 --num_workers 2 \
    "${FDR_ARGS[@]}" \
    --box_quality_gate --box_quality_mode entropy --box_quality_gamma "${gamma}" --box_quality_fusion objcond
  echo "[eval done] ${name} gamma=${gamma} -> ${out}"
}

LQC_CKPT=exps/MOWODB/PROB_FDR_LQC/t2_ft/checkpoint0110.pth
FDR_CKPT=exps/MOWODB/PROB_FDR/t2_ft/checkpoint0110.pth
test -f "${LQC_CKPT}"
test -f "${FDR_CKPT}"

ROOT=exps/MOWODB/PROB_FDR_LQC/eval_gamma_t2
run_eval lqc_g0.5 "${LQC_CKPT}" 0.5 "${ROOT}/lqc_g0.5"
run_eval lqc_g1.5 "${LQC_CKPT}" 1.5 "${ROOT}/lqc_g1.5"
run_eval lqc_g2.0 "${LQC_CKPT}" 2.0 "${ROOT}/lqc_g2.0"

# Same stronger gate on method-1+2, so the comparison stays fair.
run_eval fdr_g1.5 "${FDR_CKPT}" 1.5 "exps/MOWODB/PROB_FDR/eval_gamma_t2/fdr_g1.5"

echo "[EVAL_LQC_GAMMA_T2] all done"
