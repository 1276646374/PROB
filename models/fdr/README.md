# `models/fdr` — D-FINE 定位增强（接入 PROB 用）

> **阶段 4.1 状态**：`--use_fdr` / `--use_golsd` 可接；`use_fdr` 时每层独立 FDR 头，默认把 FDR 框写回 decoder 参考点（`--no_fdr_decoder_refine` 可关）。

## 模块关系

```text
fdr_head.py     预测四边分布 logits（层间残差细化）
    │
    ▼
fdr_ops.py      非均匀权重 W(n)、Integral、框↔边距离、GT 分箱
    │
    ├─► fgl_loss.py   Fine-Grained Localization 损失（--use_fdr）
    └─► golsd.py      GO-LSD / DDF 自蒸馏（--use_golsd，依赖 FDR）
```

与 PROB 的关系：本目录**只管定位分布**；`ProbObjectnessHead` 仍在 `prob_deformable_detr.py`，不会被替换。

## 开关与推荐默认

| 开关 | 依赖 | 默认权重 |
|------|------|----------|
| `--use_fdr` | 无 | `--fgl_loss_coef 0.15`，`reg_max=32`，`reg_scale=4.0` |
| `--use_golsd` | 建议同时 `--use_fdr` | `--ddf_loss_coef 1.5`，`--golsd_temp 5.0` |

推荐组合：FDR-only 做消融；完整方案用 **FDR + GO-LSD**。

## GO-LSD / OWOD 约定

- **Union 匹配**：各层 Hungarian 匹配取并集后，用于 `boxes` / `FGL` / `DDF` 的正样本集合；不新增伪标签。
- **未匹配样本**：DDF 用教师层分类 max-sigmoid 加权，并对 `invalid_cls_logits` 屏蔽，避免未开放类抬高权重。
- **最深层**：与教师相同，`loss_ddf` 为 0；只在 aux 层计入。

## 对应论文部件（D-FINE）

| 本文件 | 论文概念 |
|--------|----------|
| `fdr_head` + `fdr_ops.Integral` | FDR 分布头与 ∑ Pr(n)W(n) |
| `fgl_loss` | FGL Loss |
| `golsd` | GO-LSD + DDF Loss |

## 官方参考

- https://github.com/Peterande/D-FINE （`dfine_criterion.py` / `dfine_decoder.py`）
