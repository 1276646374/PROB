# 分阶段存档说明（可复原）

用 **git tag** 冻结每个成功阶段；以后改坏了可以 `git checkout <tag>` 回到该版代码。

## 已有阶段

| Tag | 含义 |
|-----|------|
| `fdr-step0-baseline` | 接入前基线标记 |
| `fdr-step1-scaffold` | `models/fdr` 脚手架 |
| `fdr-step2-fdr` | FDR 接线（`--use_fdr`） |
| `fdr-step3-golsd` | GO-LSD 接线 |
| `fdr-step4-config` | A/B/C 配置与对照 |
| `fdr-step4.1-refine` | FDR 分层头 + decoder refine 修复 |
| **`fdr-step5-mowod-success`** | **仅 FDR 在 M-OWOD T1–T4 跑通并判定有条件成功**（不含框质量门控） |
| **`fdr-step6-box-quality-ablation`** | **推理门控 + 用 q 替换物体性消融**（代码与笔记；未达一区主贡献标准） |

## step5（FDR 成功）包含什么

- 仅 FDR 训练配置：`configs/M_OWOD_PROB_FDR*.sh`（含 T2 / t2_ft→T4 流水线）
- 无效框 clamp：`models/fdr/fdr_ops.py`
- 实验总结：`docs/PROB_FDR_实验总结.md`

## step6（门控消融）包含什么

- 推理开关：`--box_quality_gate` / `--box_quality_replace_obj`
- 评测脚本：`configs/EVAL_BOX_QUALITY_GATE_T1.sh`、`EVAL_REPLACE_OBJ_WITH_Q_T1.sh`
- 笔记：`docs/BOX_QUALITY_GATE_笔记.md`
- 冲一区思路：`docs/冲一区路线_思路.md`

## 不含 / 需本地保留

- `exps/` 权重与评测日志（gitignore）：`exps/MOWODB/PROB_FDR/` 及 `eval_box_gate_t1/`、`eval_replace_obj_t1/`

## 如何回退

```bash
git fetch --tags
# 仅 FDR 成功底版（无门控代码）
git checkout fdr-step5-mowod-success
# 含门控/消融代码的记录点
git checkout fdr-step6-box-quality-ablation
```

## 权重路径（本地）

```text
exps/MOWODB/PROB_FDR/t1/checkpoint0040.pth
exps/MOWODB/PROB_FDR/t2_ft/checkpoint0110.pth
exps/MOWODB/PROB_FDR/t3_ft/checkpoint0180.pth
exps/MOWODB/PROB_FDR/t4_ft/checkpoint0260.pth
```
