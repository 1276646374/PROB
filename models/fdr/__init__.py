# ------------------------------------------------------------------------
# [FDR] Package entry for D-FINE-style localization modules used by PROB.
# Stage-1: export symbols only — training does NOT import this path yet.
# ------------------------------------------------------------------------
"""PROB 侧 FDR / GO-LSD 包。

公开接口（阶段 1 可 import；阶段 2/3 再接到 ``prob_deformable_detr``）：
"""

from .fdr_head import FDRHead, FDRMLP
from .fdr_ops import (
    Integral,
    bbox2distance,
    distance2bbox,
    translate_gt,
    weighting_function,
)
from .fgl_loss import FGLLoss, build_default_up
from .golsd import GOLSDLoss

__all__ = [
    'FDRHead',
    'FDRMLP',
    'Integral',
    'weighting_function',
    'translate_gt',
    'distance2bbox',
    'bbox2distance',
    'FGLLoss',
    'build_default_up',
    'GOLSDLoss',
]
