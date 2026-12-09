# `models/fdr` — D-FINE 定位增强（接入 PROB 用）

> **阶段 1 状态**：仅提供可 import 的模块与接口，**尚未**接入 `prob_deformable_detr` 训练/推理。  
> 关闭任何未来开关时，原 PROB 行为不变。

## 模块关系

```text
fdr_head.py     预测四边分布 logits（每层残差细化在阶段 2 接线）
    │
    ▼
fdr_ops.py      非均匀权重 W(n)、Integral、框↔边距离、GT 分箱
    │
    ├─► fgl_loss.py   Fine-Grained Localization 损失（阶段 2 进入 Criterion）
    └─► golsd.py      GO-LSD / DDF 自蒸馏（阶段 3 补全并接入）
```

与 PROB 的关系：本目录**只管定位分布**；`ProbObjectnessHead` 仍在 `prob_deformable_detr.py`，阶段 2/3 不会替换它。

## 对应论文部件（D-FINE）

| 本文件 | 论文概念 |
|--------|----------|
| `fdr_head` + `fdr_ops.Integral` | FDR 分布头与 ∑ Pr(n)W(n) |
| `fgl_loss` | FGL Loss |
| `golsd` | GO-LSD + DDF Loss |

## 官方参考

- https://github.com/Peterande/D-FINE （`src/zoo/dfine/dfine_utils.py`, `dfine_decoder.py`）

## 阶段计划

1. **本阶段**：脚手架  
2. **下一阶段**：`--use_fdr` 接到 PROB  
3. **再下一阶段**：`--use_golsd`  
