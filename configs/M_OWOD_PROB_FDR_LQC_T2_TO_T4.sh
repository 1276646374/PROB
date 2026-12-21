#!/usr/bin/env bash
# LQC incremental pipeline: Task-2, then Task-2 fine-tune through Task-4.
# Isolated under exps/MOWODB/PROB_FDR_LQC. Extra args: ${@:1}
set -euo pipefail
set -x

bash configs/M_OWOD_PROB_FDR_LQC_T2.sh ${@:1}
test -f exps/MOWODB/PROB_FDR_LQC/t2/checkpoint0050.pth
bash configs/M_OWOD_PROB_FDR_LQC_T2FT_TO_T4.sh ${@:1}

echo "[PROB_FDR_LQC] pipeline t2 to t4_ft finished OK"
