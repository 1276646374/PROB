#!/usr/bin/env bash
# 思路 A：三路融合扫参（仅推理）。目标：相对 nogate 保 U-R，少伤 CK_AP / A-OSE。
# 权重：B FDR t1. Extra args: ${@:1}
set -euo pipefail
set -x

CKPT=exps/MOWODB/PROB_FDR/t1/checkpoint0040.pth
ROOT=exps/MOWODB/PROB_FDR/eval_fusion_t1
FDR_ARGS=(--use_fdr --reg_max 32 --reg_scale 4.0 --fgl_loss_coef 0.15)
GATE=(--box_quality_gate --box_quality_mode entropy --box_quality_gamma 1.0)

run_eval () {
  local name="$1"; shift
  local out="${ROOT}/${name}"
  mkdir -p "${out}"
  python -u main_open_world.py \
    --output_dir "${out}" \
    --dataset TOWOD --PREV_INTRODUCED_CLS 0 --CUR_INTRODUCED_CLS 20 \
    --train_set 'owod_t1_train' --test_set 'owod_all_task_test' \
    --epochs 41 --model_type 'prob' --obj_loss_coef 8e-4 --obj_temp 1.3 \
    --pretrain "${CKPT}" --eval --wandb_project '' \
    --batch_size 3 --num_workers 2 \
    "${FDR_ARGS[@]}" \
    "$@"
  echo "[eval done] ${name} -> ${out}"
}

# baselines already known; re-run soft/objcond variants
run_eval soft_t0.5 "${GATE[@]}" --box_quality_fusion soft --box_quality_tau 0.5
run_eval soft_t0.7 "${GATE[@]}" --box_quality_fusion soft --box_quality_tau 0.7
run_eval soft_t0.9 "${GATE[@]}" --box_quality_fusion soft --box_quality_tau 0.9
run_eval objcond   "${GATE[@]}" --box_quality_fusion objcond

echo "[EVAL_FUSION_SWEEP_T1] all done"
