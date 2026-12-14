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
| **`fdr-step5-mowod-success`** | **仅 FDR 在 M-OWOD T1–T4 跑通并判定有条件成功**（不含后续框质量门控） |

## 本阶段（step5）包含什么

- 仅 FDR 训练配置：`configs/M_OWOD_PROB_FDR*.sh`（含 T2 / t2_ft→T4 流水线）
- 无效框 clamp 等训练稳定性修复：`models/fdr/fdr_ops.py`
- 实验总结：`docs/PROB_FDR_实验总结.md`

## 本阶段不包含

- 框质量门控（思路 1 / `--box_quality_gate`）——作为 **下一步** 单独存档
- `exps/` 下权重与日志（默认 gitignore；本地目录 `exps/MOWODB/PROB_FDR/` 请自行备份）

## 如何回到本阶段代码

```bash
git fetch --tags
git checkout fdr-step5-mowod-success
# 或新建分支继续改而不动 tag：
git checkout -b work-from-fdr-success fdr-step5-mowod-success
```

## 权重路径（本地）

```text
exps/MOWODB/PROB_FDR/t1/checkpoint0040.pth
exps/MOWODB/PROB_FDR/t2_ft/checkpoint0110.pth
exps/MOWODB/PROB_FDR/t3_ft/checkpoint0180.pth
exps/MOWODB/PROB_FDR/t4_ft/checkpoint0260.pth
```
