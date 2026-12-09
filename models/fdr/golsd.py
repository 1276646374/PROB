# ------------------------------------------------------------------------
# [GO-LSD] Global Optimal Localization Self-Distillation
#
# Stage-1: skeleton + documented API only (methods raise or return empty).
# Stage-3: implement union matching distillation + DDF and wire Criterion.
# ------------------------------------------------------------------------
"""GO-LSD / DDF 脚手架。

作用（阶段 3 才会真正启用）：
    - 用 decoder **最深层**的边分布作为教师；
    - 蒸馏到浅层分布；
    - 用各层匹配的并集（union）做更全局的定位对齐；
    - DDF（Decoupled Distillation Focal）对匹配/未匹配样本解耦加权。

阶段 1：只固定接口，避免训练误调用；调用 ``compute_loss`` 会得到明确错误提示。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class GOLSDLoss(nn.Module):
    """Global Optimal Localization Self-Distillation（骨架）。

    Args:
        temperature: 蒸馏温度 T（DDF 中对 logits 做平滑）。
        reg_max: 与 FDR 分布 bin 一致。
    """

    def __init__(self, temperature: float = 1.0, reg_max: int = 32):
        super().__init__()
        self.temperature = temperature
        self.reg_max = reg_max

    def compute_loss(
        self,
        layer_corner_logits: Sequence[torch.Tensor],
        layer_indices: Sequence[Any],
        unmatched_mask_per_layer: Optional[Sequence[Any]] = None,
        confidences: Optional[Sequence[torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:
        """计算 GO-LSD / DDF 损失字典。

        Args:
            layer_corner_logits: 长度 = decoder 层数；每项 [B, Q, 4*(reg_max+1)]。
            layer_indices: 每层 Hungarian 匹配结果（与 DETR criterion 同形）。
            unmatched_mask_per_layer: 可选，未匹配 query 掩码。
            confidences: 可选，分类置信度，供 DDF 加权。

        Returns:
            例如 ``{'loss_ddf': tensor}``。

        Raises:
            NotImplementedError: 阶段 1 未实现；阶段 3 删除此 raise 并补全。
        """
        raise NotImplementedError(
            "[GO-LSD] Stage-1 scaffold only. "
            "Implement distillation in Stage-3 (see docs/任务计划.md)."
        )

    @staticmethod
    def kl_div_logits(student: torch.Tensor, teacher: torch.Tensor, temperature: float) -> torch.Tensor:
        """工具：温度缩放后的 KL(teacher || student)，供阶段 3 使用。"""
        t = temperature
        log_p = F.log_softmax(student / t, dim=-1)
        q = F.softmax(teacher.detach() / t, dim=-1)
        return F.kl_div(log_p, q, reduction='none').sum(dim=-1) * (t * t)
