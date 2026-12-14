#!/usr/bin/env bash
# Inference-only OW box-quality gate on B (FDR) T1 checkpoint.
# Compares: no gate / peak γ=1 / peak γ=2 / entropy γ=1
# Extra args appended to every run: ${@:1}
set -euo pipefail
set -x

CKPT=exps/MOWODB/PROB_FDR/t1/checkpoint0040.pth
ROOT=exps/MOWODB/PROB_FDR/eval_box_gate_t1
FDR_ARGS=(--use_fdr --reg_max 32 --reg_scale 4.0 --fgl_loss_coef 0.15)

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

# baseline (should match train-time T1 metrics)
run_eval nogate

# gated variants
run_eval peak_g1 --box_quality_gate --box_quality_mode peak --box_quality_gamma 1.0
run_eval peak_g2 --box_quality_gate --box_quality_mode peak --box_quality_gamma 2.0
run_eval ent_g1  --box_quality_gate --box_quality_mode entropy --box_quality_gamma 1.0

echo "[EVAL_BOX_QUALITY_GATE_T1] all done"
