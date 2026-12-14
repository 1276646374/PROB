# 框质量门控 / 打分消融笔记（step6）

> 状态：仅推理，不重训。权重 = `exps/MOWODB/PROB_FDR/t1/checkpoint0040.pth`。  
> 代码开关：`--box_quality_gate` / `--box_quality_replace_obj` + `mode`/`gamma`。  
> 评测日志：`exps/MOWODB/PROB_FDR/eval_box_gate_t1/`、`eval_replace_obj_t1/`。

## 分数公式

| 名称 | 公式 | 开关 |
|------|------|------|
| 原 PROB / nogate | `cls × obj` | 默认 |
| 门控（创新②试探） | `cls × obj × q^γ` | `--box_quality_gate` |
| 替换物体性（消融） | `cls × q^γ` | `--box_quality_replace_obj` |

\(q\) 来自 FDR 四边分布：`peak`（最大 bin 概率均值）或 `entropy`（\(1-H/\log K\) 均值）。

## T1 门控结果（相对 nogate）

| 设置 | U_R50 | CK_AP | CK_R | U_AP | AOSA |
|------|-------|-------|------|------|------|
| nogate | 21.45 | 57.17 | 72.53 | 0.38 | 11089 |
| peak γ=1 | 21.31 | 54.79 | 72.93 | 4.76 | 16071 |
| peak γ=2 | 21.07 | 50.87 | 72.96 | 4.76 | 21482 |
| **entropy γ=1** | 21.37 | 56.00 | 72.91 | **9.32** | 14878 |

读法：entropy 门控几乎保住 U-R，显著救回 U_AP；Known AP 略降；A-OSE 变差 → **尚不足作一区主贡献**，可作分析/消融。

## T1 替换物体性消融

| 设置 | U_R50 | CK_AP | CK_R | U_AP | AOSA |
|------|-------|-------|------|------|------|
| cls × obj | 21.44 | **57.16** | **72.53** | 0.38 | 11091 |
| cls × q(ent) | 22.29 | 51.33 | 59.63 | 4.68 | 1629 |
| cls × q(peak) | 22.27 | 51.16 | 60.94 | 1.56 | 1878 |

读法：**q 不能直接替代物体性**（Known 大降）。物体性仍必要；q 更适合与 obj 融合而非替换。

## 与复现 PROB / 论文（T1 摘录）

| 方法 | U-R | CK mAP |
|------|-----|--------|
| 论文 PROB | 19.4 | 59.5 |
| A 本地复现 | 18.73 | 59.55 |
| B FDR (nogate) | 21.46 | 57.16 |
| B + entropy 门控 | 21.37 | 56.00 |
