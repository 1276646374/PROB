# ------------------------------------------------------------------------
# [FDR] Fine-grained Distribution Refinement — pure ops
# Adapted from D-FINE (https://github.com/Peterande/D-FINE) for PROB.
#
# Stage-1 role: standalone helpers. NOT wired into PROB training yet.
# Stage-2 will use these when decoding FDR distributions into boxes
# and when mapping GT edges into distribution bins for FGL.
# ------------------------------------------------------------------------
"""分布 ↔ 框 的编解码与非均匀权重函数。

概念（对应 D-FINE FDR）：
- 每个框的四条边（左/上/右/下）各有一条长度为 ``reg_max+1`` 的离散分布；
- ``weighting_function`` 给出非均匀 bin 位置 W(n)；
- ``Integral`` 用 Softmax(logits) 与 W(n) 做加权和，得到边偏移；
- ``distance2bbox`` / ``bbox2distance`` 在参考框与边距离之间转换。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from util.box_ops import box_xyxy_to_cxcywh


def weighting_function(reg_max: int, up: torch.Tensor, reg_scale: float, deploy: bool = False):
    """非均匀权重序列 W(n)，长度 ``reg_max+1``。

    Args:
        reg_max: 离散 bin 上界索引（bin 个数为 reg_max+1）。
        up: 控制最大偏移幅度的张量（D-FINE 中常为可学习/缓冲参数）。
        reg_scale: 控制 W(n) 弯曲程度。
        deploy: 部署模式（与官方实现一致的分支）。

    Returns:
        一维权重张量，用于 Integral / translate_gt。
    """
    if deploy:
        upper_bound1 = (abs(up[0]) * abs(reg_scale)).item()
        upper_bound2 = (abs(up[0]) * abs(reg_scale) * 2).item()
        step = (upper_bound1 + 1) ** (2 / (reg_max - 2))
        left_values = [-((step) ** i) + 1 for i in range(reg_max // 2 - 1, 0, -1)]
        right_values = [(step) ** i - 1 for i in range(1, reg_max // 2)]
        values = (
            [-upper_bound2]
            + left_values
            + [torch.zeros_like(up[0][None])]
            + right_values
            + [upper_bound2]
        )
        return torch.tensor(values, dtype=up.dtype, device=up.device)

    # Build on CPU as a plain float list then cast — avoids cat() issues when
    # mixing 0-dim tensors with Python floats under newer PyTorch.
    upper_bound1 = float(abs(up[0]) * abs(reg_scale))
    upper_bound2 = float(abs(up[0]) * abs(reg_scale) * 2)
    step = (upper_bound1 + 1) ** (2 / (reg_max - 2))
    left_values = [-((step) ** i) + 1 for i in range(reg_max // 2 - 1, 0, -1)]
    right_values = [(step) ** i - 1 for i in range(1, reg_max // 2)]
    values = [-upper_bound2] + left_values + [0.0] + right_values + [upper_bound2]
    return torch.tensor(values, dtype=up.dtype, device=up.device)


def translate_gt(gt: torch.Tensor, reg_max: int, reg_scale: float, up: torch.Tensor):
    """把连续边偏移 GT 映射到相邻两个 bin 的插值权重。

    Returns:
        indices, weight_right, weight_left
    """
    gt = gt.reshape(-1)
    function_values = weighting_function(reg_max, up, reg_scale)

    diffs = function_values.unsqueeze(0) - gt.unsqueeze(1)
    mask = diffs <= 0
    closest_left_indices = torch.sum(mask, dim=1) - 1

    indices = closest_left_indices.float()
    weight_right = torch.zeros_like(indices)
    weight_left = torch.zeros_like(indices)

    valid_idx_mask = (indices >= 0) & (indices < reg_max)
    valid_indices = indices[valid_idx_mask].long()

    left_values = function_values[valid_indices]
    right_values = function_values[valid_indices + 1]
    left_diffs = torch.abs(gt[valid_idx_mask] - left_values)
    right_diffs = torch.abs(right_values - gt[valid_idx_mask])

    weight_right[valid_idx_mask] = left_diffs / (left_diffs + right_diffs)
    weight_left[valid_idx_mask] = 1.0 - weight_right[valid_idx_mask]

    invalid_idx_mask_neg = indices < 0
    weight_right[invalid_idx_mask_neg] = 0.0
    weight_left[invalid_idx_mask_neg] = 1.0
    indices[invalid_idx_mask_neg] = 0.0

    invalid_idx_mask_pos = indices >= reg_max
    weight_right[invalid_idx_mask_pos] = 1.0
    weight_left[invalid_idx_mask_pos] = 0.0
    indices[invalid_idx_mask_pos] = reg_max - 0.1

    return indices, weight_right, weight_left


def distance2bbox(
    points: torch.Tensor,
    distance: torch.Tensor,
    reg_scale: float,
    eps: float = 1e-4,
):
    """边距离 → cxcywh 框。

    Args:
        points: 参考框 [..., 4] = (cx, cy, w, h)
        distance: 四边距离 [..., 4]（左、上、右、下，与 D-FINE 一致）
        reg_scale: 与 W(n) 配套的尺度
        eps: 最小边长，避免翻转/零面积框导致 matcher GIoU assert 崩溃

    Note:
        大边距时 x2<x1 / y2<y1 会出现；这里强制合法后再转 cxcywh。
    """
    reg_scale = abs(reg_scale)
    x1 = points[..., 0] - (0.5 * reg_scale + distance[..., 0]) * (points[..., 2] / reg_scale)
    y1 = points[..., 1] - (0.5 * reg_scale + distance[..., 1]) * (points[..., 3] / reg_scale)
    x2 = points[..., 0] + (0.5 * reg_scale + distance[..., 2]) * (points[..., 2] / reg_scale)
    y2 = points[..., 1] + (0.5 * reg_scale + distance[..., 3]) * (points[..., 3] / reg_scale)
    # Keep xyxy ordered so box_cxcywh_to_xyxy → GIoU never hits inverted boxes
    x2 = torch.maximum(x2, x1 + eps)
    y2 = torch.maximum(y2, y1 + eps)
    bboxes = torch.stack([x1, y1, x2, y2], -1)
    return box_xyxy_to_cxcywh(bboxes)


def bbox2distance(points, bbox, reg_max, reg_scale, up, eps=0.1):
    """GT 框（xyxy）相对参考框 → 分箱索引与左右插值权重。"""
    reg_scale = abs(reg_scale)
    left = (points[:, 0] - bbox[:, 0]) / (points[..., 2] / reg_scale + 1e-16) - 0.5 * reg_scale
    top = (points[:, 1] - bbox[:, 1]) / (points[..., 3] / reg_scale + 1e-16) - 0.5 * reg_scale
    right = (bbox[:, 2] - points[:, 0]) / (points[..., 2] / reg_scale + 1e-16) - 0.5 * reg_scale
    bottom = (bbox[:, 3] - points[:, 1]) / (points[..., 3] / reg_scale + 1e-16) - 0.5 * reg_scale
    four_lens = torch.stack([left, top, right, bottom], -1)
    four_lens, weight_right, weight_left = translate_gt(four_lens, reg_max, reg_scale, up)
    if reg_max is not None:
        four_lens = four_lens.clamp(min=0, max=reg_max - eps)
    return four_lens.reshape(-1).detach(), weight_right.detach(), weight_left.detach()


class Integral(nn.Module):
    """从分布 logits 积分出四边距离：sum_n Softmax(logits)_n * W(n)。"""

    def __init__(self, reg_max: int = 32):
        super().__init__()
        self.reg_max = reg_max

    def forward(self, x: torch.Tensor, project: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        x = F.softmax(x.reshape(-1, self.reg_max + 1), dim=1)
        x = F.linear(x, project.to(x.device)).reshape(-1, 4)
        return x.reshape(list(shape[:-1]) + [-1])
