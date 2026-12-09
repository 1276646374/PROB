# ------------------------------------------------------------------------
# [FDR] Distribution prediction head (D-FINE style) for PROB
#
# Stage-1: module exists and is importable; NOT attached to DeformableDETR.
# Stage-2: will replace/parallel the 4-D bbox MLP when --use_fdr is on.
# ------------------------------------------------------------------------
"""FDR 分布预测头。

作用：
    将 decoder 的 query 隐状态映射为四条边的离散分布 logits。
    输出通道为 ``4 * (reg_max + 1)``，可按层做残差细化（阶段 2 接线）。

与 PROB 原 ``bbox_embed``（输出 4 维 cxcywh 残差）的关系：
    - 原路径：直接回归 4 个数；
    - FDR 路径：回归分布，再经 ``fdr_ops.Integral`` + ``distance2bbox`` 得到框。
"""

from __future__ import annotations

import torch
import torch.nn as nn


class FDRMLP(nn.Module):
    """简单多层感知机，与 DETR/D-FINE 常用 bbox MLP 同构。"""

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, num_layers: int = 3):
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(
            nn.Linear(n, k) for n, k in zip([input_dim] + h, h + [output_dim])
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for i, layer in enumerate(self.layers):
            x = torch.relu(layer(x)) if i < self.num_layers - 1 else layer(x)
        return x


class FDRHead(nn.Module):
    """Fine-grained Distribution Refinement 头。

    Args:
        hidden_dim: 与 transformer ``d_model`` 一致（PROB 默认 256）。
        reg_max: 分布 bin 最大索引（bin 数 = reg_max+1，D-FINE 常用 32）。
        num_layers: MLP 层数。

    Forward:
        hs: [B, Q, C] 或任意前导维 + C
        返回 pred_corners: 同前导维 + ``4*(reg_max+1)``
    """

    def __init__(self, hidden_dim: int = 256, reg_max: int = 32, num_layers: int = 3):
        super().__init__()
        self.reg_max = reg_max
        self.num_bins = reg_max + 1
        self.corner_dim = 4 * self.num_bins
        self.bbox_dist_embed = FDRMLP(hidden_dim, hidden_dim, self.corner_dim, num_layers)
        # 末层零初始化：阶段 2 接入时残差更稳（与 DETR bbox 头习惯一致）
        nn.init.constant_(self.bbox_dist_embed.layers[-1].weight.data, 0)
        nn.init.constant_(self.bbox_dist_embed.layers[-1].bias.data, 0)

    def forward(self, hs: torch.Tensor) -> torch.Tensor:
        return self.bbox_dist_embed(hs)

    def residual_refine(self, hs: torch.Tensor, prev_logits: torch.Tensor) -> torch.Tensor:
        """层间残差细化：当前层增量 + 上一层分布 logits。

        阶段 2 在 decoder 各层调用；阶段 1 仅提供接口。
        """
        return self.forward(hs) + prev_logits
