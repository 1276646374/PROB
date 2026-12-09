# ------------------------------------------------------------------------
# [FDR] Fine-Grained Localization (FGL) Loss
#
# Stage-1: importable API. Stage-2: hooked into SetCriterion when --use_fdr.
# Inspired by D-FINE FGL / Distribution Focal Loss ideas.
# ------------------------------------------------------------------------
"""Fine-Grained Localization Loss（FGL）。

作用：
    监督 FDR 预测的边分布，使概率质量落在 GT 边偏移对应的相邻 bin 上，
    并用 IoU 类权重鼓励低不确定、更尖的分布。

阶段 1：提供 ``FGLLoss`` 接口与可运行实现，**训练循环尚未调用**。
阶段 2：在匹配到的 query 上计算并加入 ``weight_dict['loss_fgl']``。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .fdr_ops import bbox2distance, weighting_function


class FGLLoss(nn.Module):
    """对匹配样本的 corner 分布做分箱插值 CE，可选 IoU 加权。

    Args:
        reg_max: 与 FDRHead 一致。
        reg_scale: 与 weighting_function 一致。
        unactivated: 若 True，输入为 logits，内部 softmax；否则视为已是概率。
    """

    def __init__(self, reg_max: int = 32, reg_scale: float = 4.0):
        super().__init__()
        self.reg_max = reg_max
        self.reg_scale = reg_scale

    def forward(
        self,
        pred_corners: torch.Tensor,
        ref_boxes_cxcywh: torch.Tensor,
        target_boxes_xyxy: torch.Tensor,
        weight: torch.Tensor | None = None,
        up: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """计算 FGL。

        Args:
            pred_corners: [N, 4*(reg_max+1)] 匹配 query 的分布 logits。
            ref_boxes_cxcywh: [N, 4] 参考框（初步框）。
            target_boxes_xyxy: [N, 4] GT，xyxy。
            weight: [N] 可选样本权重（如 IoU）；默认全 1。
            up: weighting 上界参数；默认 ``ones(1)`` 与官方用法兼容。

        Returns:
            标量损失（已按权重归约）。
        """
        if pred_corners.numel() == 0:
            return pred_corners.sum() * 0.0

        if up is None:
            up = torch.tensor([1.0], device=pred_corners.device, dtype=pred_corners.dtype)

        # GT → bin 索引与左右插值权重
        target_left, weight_right, weight_left = bbox2distance(
            ref_boxes_cxcywh,
            target_boxes_xyxy,
            self.reg_max,
            self.reg_scale,
            up,
        )
        # target_left: [N*4], weights: [N*4]
        target_left = target_left.long().clamp(0, self.reg_max - 1)
        target_right = (target_left + 1).clamp(max=self.reg_max)

        pred = pred_corners.reshape(-1, self.reg_max + 1)
        loss_left = F.cross_entropy(pred, target_left, reduction='none')
        loss_right = F.cross_entropy(pred, target_right, reduction='none')
        loss = weight_left * loss_left + weight_right * loss_right

        loss = loss.reshape(-1, 4).mean(dim=1)  # 每条边平均 → 每框
        if weight is None:
            weight = torch.ones_like(loss)
        else:
            weight = weight.reshape(-1).to(loss.dtype)
        return (loss * weight).sum() / weight.sum().clamp(min=1.0)


def build_default_up(device, dtype=torch.float32) -> torch.Tensor:
    """阶段 2 可改为 nn.Parameter；阶段 1 仅工具函数。"""
    return torch.ones(1, device=device, dtype=dtype)
