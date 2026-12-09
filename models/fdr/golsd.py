# ------------------------------------------------------------------------
# [GO-LSD] Global Optimal Localization Self-Distillation
#
# Stage-3: DDF distillation (final-layer corners → earlier layers) +
#          union matching helpers. Ported conceptually from D-FINE
#          `dfine_criterion.loss_local` / `_get_go_indices`.
# ------------------------------------------------------------------------
"""GO-LSD / DDF for PROB+FDR.

作用：
    - 最深层边分布作教师，蒸馏到浅层；
    - 匹配样本用 IoU 加权，未匹配样本用教师分类置信度加权（DDF）；
    - 可选「各层 Hungarian 匹配并集」扩大定位监督覆盖。

OWOD 约定（阶段 3）：
    - Union 仍只覆盖「某层曾匹配到 GT」的 query；未知框在训练中已作类 80 的框 GT，
      不会单独发明伪未知标签。
    - 未匹配权重取自教师 ``pred_logits`` 的 max-sigmoid，并对 ``invalid_cls_logits``
      置极小值，避免未开放类抬高置信度。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class GOLSDLoss(nn.Module):
    """Global Optimal Localization Self-Distillation（DDF）。

    Args:
        temperature: 蒸馏温度 T（默认 5，与 D-FINE 一致）。
        reg_max: 与 FDR 分布 bin 一致。
        batch_scale_base: 平衡不同 GPU batch 的缩放基数（D-FINE 用 8）。
    """

    def __init__(
        self,
        temperature: float = 5.0,
        reg_max: int = 32,
        batch_scale_base: float = 8.0,
    ):
        super().__init__()
        self.temperature = temperature
        self.reg_max = reg_max
        self.batch_scale_base = batch_scale_base

    def compute_loss(
        self,
        pred_corners: torch.Tensor,
        teacher_corners: torch.Tensor,
        teacher_logits: torch.Tensor,
        matched_idx: Tuple[torch.Tensor, torch.Tensor],
        matched_ious: Optional[torch.Tensor] = None,
        invalid_cls_logits: Optional[Sequence[int]] = None,
    ) -> Dict[str, torch.Tensor]:
        """对单层学生分布计算 ``loss_ddf``。

        Args:
            pred_corners: [B, Q, 4*(reg_max+1)] 学生（浅层）logits。
            teacher_corners: [B, Q, 4*(reg_max+1)] 教师（最深层）logits。
            teacher_logits: [B, Q, C] 教师分类 logits（未匹配权重）。
            matched_idx: ``(batch_idx, query_idx)``，与 DETR ``_get_src_permutation_idx`` 同形。
            matched_ious: [N_matched] 匹配对 IoU；若 None 则匹配权重为 1。
            invalid_cls_logits: OWOD 未开放类下标，计算置信度前屏蔽。

        Returns:
            ``{'loss_ddf': tensor}``。
        """
        if pred_corners is None or teacher_corners is None:
            device = teacher_logits.device
            return {'loss_ddf': torch.zeros((), device=device)}

        # Final layer vs itself → skip
        if torch.equal(pred_corners, teacher_corners):
            return {'loss_ddf': pred_corners.sum() * 0.0}

        B, Q, _ = pred_corners.shape
        R = self.reg_max + 1
        T = self.temperature
        device = pred_corners.device

        pred = pred_corners.reshape(-1, R)
        teach = teacher_corners.reshape(-1, R)

        # confidence from teacher cls (unmatched default)
        tl = teacher_logits
        if invalid_cls_logits is not None and len(invalid_cls_logits) > 0:
            tl = teacher_logits.clone()
            tl[:, :, invalid_cls_logits] = -1e10
        weight_bq = tl.sigmoid().amax(dim=-1)  # [B, Q]

        mask_bq = torch.zeros(B, Q, dtype=torch.bool, device=device)
        if matched_idx[0].numel() > 0:
            mask_bq[matched_idx[0], matched_idx[1]] = True
            if matched_ious is not None:
                weight_bq = weight_bq.clone()
                weight_bq[matched_idx[0], matched_idx[1]] = matched_ious.to(weight_bq.dtype)

        weight = weight_bq.unsqueeze(-1).expand(-1, -1, 4).reshape(-1).detach()
        mask = mask_bq.unsqueeze(-1).expand(-1, -1, 4).reshape(-1)

        kl = self.kl_div_logits(pred, teach, T)  # [B*Q*4]
        loss_vec = weight * kl

        batch_scale = self.batch_scale_base / max(B, 1)
        num_pos = (mask.sum().float() * batch_scale).clamp(min=0.0).sqrt()
        num_neg = ((~mask).sum().float() * batch_scale).clamp(min=0.0).sqrt()

        loss_pos = loss_vec[mask].mean() if mask.any() else pred.sum() * 0.0
        loss_neg = loss_vec[~mask].mean() if (~mask).any() else pred.sum() * 0.0
        denom = (num_pos + num_neg).clamp(min=1e-6)
        loss_ddf = (loss_pos * num_pos + loss_neg * num_neg) / denom
        return {'loss_ddf': loss_ddf}

    @staticmethod
    def kl_div_logits(student: torch.Tensor, teacher: torch.Tensor, temperature: float) -> torch.Tensor:
        """温度缩放后的逐样本 KL(teacher || student)，返回 [N]。"""
        t = temperature
        log_p = F.log_softmax(student / t, dim=-1)
        q = F.softmax(teacher.detach() / t, dim=-1)
        return F.kl_div(log_p, q, reduction='none').sum(dim=-1) * (t * t)

    @staticmethod
    def get_go_indices(
        indices: Sequence[Tuple[torch.Tensor, torch.Tensor]],
        indices_aux_list: Sequence[Sequence[Tuple[torch.Tensor, torch.Tensor]]],
    ) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        """各层 Hungarian 匹配的并集（D-FINE ``_get_go_indices``）。

        对每个 (query, gt) 对按出现次数排序后，每个 query 只保留一个 GT，
        避免一对多冲突。
        """
        merged = list(indices)
        for indices_aux in indices_aux_list:
            merged = [
                (torch.cat([idx1[0], idx2[0]]), torch.cat([idx1[1], idx2[1]]))
                for idx1, idx2 in zip(merged, indices_aux)
            ]

        results: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for ind_pair in merged:
            if ind_pair[0].numel() == 0:
                device = ind_pair[0].device
                results.append(
                    (torch.zeros(0, dtype=torch.int64, device=device),
                     torch.zeros(0, dtype=torch.int64, device=device))
                )
                continue
            ind = torch.cat([ind_pair[0][:, None], ind_pair[1][:, None]], 1)
            unique, counts = torch.unique(ind, return_counts=True, dim=0)
            unique_sorted = unique[torch.argsort(counts, descending=True)]
            column_to_row = {}
            for idx in unique_sorted:
                row_idx, col_idx = idx[0].item(), idx[1].item()
                if row_idx not in column_to_row:
                    column_to_row[row_idx] = col_idx
            device = ind.device
            final_rows = torch.tensor(list(column_to_row.keys()), device=device, dtype=torch.long)
            final_cols = torch.tensor(list(column_to_row.values()), device=device, dtype=torch.long)
            results.append((final_rows, final_cols))
        return results
