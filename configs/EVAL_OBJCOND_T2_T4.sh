#!/usr/bin/env bash
# 将 T1 最优融合 objcond 推到 T2_ft / T3_ft / T4_ft（仅推理）。
# 每个任务同时评 nogate 与 objcond，便于同权重对照。
# Extra args: ${@:1}
set -euo pipefail
set -x

ROOT=exps/MOWODB/PROB_FDR/eval_objcond_t2_t4
FDR_ARGS=(--use_fdr --reg_max 32 --reg_scale 4.0 --fgl_loss_coef 0.15)
GATE=(--box_quality_gate --box_quality_mode entropy --box_quality_gamma 1.0 --box_quality_fusion objcond)

run_eval () {
  local name="$1"
  local prev="$2"
  local cur="$3"
  local ckpt="$4"
  shift 4
  local out="${ROOT}/${name}"
  mkdir -p "${out}"
  python -u main_open_world.py \
    --output_dir "${out}" \
    --dataset TOWOD --PREV_INTRODUCED_CLS "${prev}" --CUR_INTRODUCED_CLS "${cur}" \
    --train_set 'owod_t1_train' --test_set 'owod_all_task_test' \
    --epochs 1 --model_type 'prob' --obj_loss_coef 8e-4 --obj_temp 1.3 \
    --pretrain "${ckpt}" --eval --wandb_project '' \
    --batch_size 3 --num_workers 2 \
    "${FDR_ARGS[@]}" \
    "$@"
  echo "[eval done] ${name} -> ${out}"
}

# T2_ft
CKPT2=exps/MOWODB/PROB_FDR/t2_ft/checkpoint0110.pth
run_eval t2_nogate 20 20 "${CKPT2}"
run_eval t2_objcond 20 20 "${CKPT2}" "${GATE[@]}"

# T3_ft
CKPT3=exps/MOWODB/PROB_FDR/t3_ft/checkpoint0180.pth
run_eval t3_nogate 40 20 "${CKPT3}"
run_eval t3_objcond 40 20 "${CKPT3}" "${GATE[@]}"

# T4_ft
CKPT4=exps/MOWODB/PROB_FDR/t4_ft/checkpoint0260.pth
run_eval t4_nogate 60 20 "${CKPT4}"
run_eval t4_objcond 60 20 "${CKPT4}" "${GATE[@]}"

echo "[EVAL_OBJCOND_T2_T4] all done"
