#!/usr/bin/env bash
# Stage-4 A/B/C matched-GT score analysis (same protocol).
# A: original PROB t1 | B: FDR smoke | C: FDR+GO-LSD smoke
# Usage: bash configs/COMPARE_ABC_ANALYZE.sh [max_images]
set -euo pipefail
MAX_IMAGES=${1:-10246}
OUT_DIR=exps/MOWODB/PROB/compare_abc
mkdir -p "${OUT_DIR}"

COMMON=(
  --dataset TOWOD --PREV_INTRODUCED_CLS 0 --CUR_INTRODUCED_CLS 20
  --test_set owod_all_task_test --model_type prob --obj_temp 1.3
  --batch_size 4 --num_workers 4 --device cuda
  --max_images "${MAX_IMAGES}" --iou_thr 0.0
)

echo "[A] baseline PROB t1"
python -u tools/analyze_known_unk_scores.py \
  "${COMMON[@]}" \
  --resume exps/MOWODB/PROB/t1/checkpoint0040.pth \
  --out "${OUT_DIR}/A_prob_scores.json"

echo "[B] FDR-only smoke"
python -u tools/analyze_known_unk_scores.py \
  "${COMMON[@]}" --use_fdr \
  --resume exps/MOWODB/PROB/t1_fdr_smoke/checkpoint0041.pth \
  --out "${OUT_DIR}/B_fdr_scores.json"

echo "[C] FDR+GO-LSD smoke"
python -u tools/analyze_known_unk_scores.py \
  "${COMMON[@]}" --use_fdr --use_golsd \
  --resume exps/MOWODB/PROB/t1_fdr_golsd_smoke/checkpoint0042.pth \
  --out "${OUT_DIR}/C_fdr_golsd_scores.json"

echo "[done] results under ${OUT_DIR}"
