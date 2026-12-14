#!/usr/bin/env bash
# Ablation (inference only): replace objectness with box quality q.
# score = cls × q   vs   baseline score = cls × obj
# Uses B FDR T1 ckpt. Extra args: ${@:1}
set -euo pipefail
set -x

CKPT=exps/MOWODB/PROB_FDR/t1/checkpoint0040.pth
ROOT=exps/MOWODB/PROB_FDR/eval_replace_obj_t1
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

# A: original PROB scoring on FDR model
run_eval cls_x_obj

# B: replace objectness with q (entropy / peak)
run_eval cls_x_q_ent --box_quality_replace_obj --box_quality_mode entropy --box_quality_gamma 1.0
run_eval cls_x_q_peak --box_quality_replace_obj --box_quality_mode peak --box_quality_gamma 1.0

echo "[EVAL_REPLACE_OBJ_WITH_Q_T1] all done"
