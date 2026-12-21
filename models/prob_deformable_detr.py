# ------------------------------------------------------------------------
# Deformable DETR
# Copyright (c) 2020 SenseTime. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Modified from DETR (https://github.com/facebookresearch/detr)
# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
# -----------------------------------------------------------------------
"""
Deformable DETR model and criterion classes.
"""
import torch
import torch.nn.functional as F
from torch import nn
import math

from util import box_ops
from util.misc import (NestedTensor, nested_tensor_from_tensor_list,
                       accuracy, get_world_size, interpolate,
                       is_dist_avail_and_initialized, inverse_sigmoid)

from .backbone import build_backbone
from .matcher import build_matcher
from .segmentation import (DETRsegm, PostProcessPanoptic, PostProcessSegm,
                           dice_loss)
from .segmentation import sigmoid_focal_loss as seg_sigmoid_focal_loss
from .deformable_transformer import build_deforamble_transformer
import copy


def _get_clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for i in range(N)])


def box_quality_from_corners(pred_corners: torch.Tensor, reg_max: int = 32, mode: str = 'peak'):
    """Per-query box confidence from FDR edge distributions (inference gate).

    Args:
        pred_corners: [B, Q, 4 * (reg_max + 1)] raw corner logits
        reg_max: FDR bin index max (bins = reg_max + 1)
        mode: 'peak' = mean of max-bin prob over 4 edges;
              'entropy' = mean of (1 - H/log K) over 4 edges (sharp → 1)

    Returns:
        q: [B, Q] in (0, 1], higher = sharper / more confident box distribution
    """
    bins = reg_max + 1
    b, qn, c = pred_corners.shape
    assert c == 4 * bins, f'pred_corners last dim {c} != 4*(reg_max+1)={4 * bins}'
    probs = F.softmax(pred_corners.reshape(b, qn, 4, bins), dim=-1)
    if mode == 'peak':
        return probs.max(dim=-1).values.mean(dim=-1)
    if mode == 'entropy':
        log_k = math.log(float(bins))
        ent = -(probs * (probs.clamp_min(1e-8).log())).sum(dim=-1)  # [B,Q,4]
        return (1.0 - ent / log_k).clamp(0.0, 1.0).mean(dim=-1)
    raise ValueError(f'unknown box quality mode: {mode}')


def sigmoid_focal_loss(inputs, targets, num_boxes, alpha: float = 0.25, gamma: float = 2, num_classes: int = 81, empty_weight: float = 0.1):
    """
    Loss used in RetinaNet for dense detection: https://arxiv.org/abs/1708.02002.
    Args:
        inputs: A float tensor of arbitrary shape.
                The predictions for each example.
        targets: A float tensor with the same shape as inputs. Stores the binary
                 classification label for each element in inputs
                (0 for the negative class and 1 for the positive class).
        alpha: (optional) Weighting factor in range (0,1) to balance
                positive vs negative examples. Default = -1 (no weighting).
        gamma: Exponent of the modulating factor (1 - p_t) to
               balance easy vs hard examples.
    Returns:
        Loss tensor
    """
    prob = inputs.sigmoid()
    W = torch.ones(num_classes, dtype=prob.dtype, layout=prob.layout, device=prob.device)
    W[-1] = empty_weight
    ce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none", weight=W)
    
    p_t = prob * targets + (1 - prob) * (1 - targets)
    loss = ce_loss * ((1 - p_t) ** gamma)

    if alpha >= 0:
        alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
        loss = alpha_t * loss

    return loss.mean(1).sum() / num_boxes


class ProbObjectnessHead(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.flatten = nn.Flatten(0,1)
        self.objectness_bn = nn.BatchNorm1d(hidden_dim, affine=False)

    def freeze_prob_model(self):
        self.objectness_bn.eval()
        
    def forward(self, x):
        out=self.flatten(x)
        out=self.objectness_bn(out).unflatten(0, x.shape[:2])
        return out.norm(dim=-1)**2
    
    
class FullProbObjectnessHead(nn.Module):
    def __init__(self, hidden_dim=256, device='cpu'):
        super().__init__()
        self.flatten = nn.Flatten(0, 1)
        self.momentum = 0.1
        self.obj_mean=nn.Parameter(torch.ones(hidden_dim, device=device), requires_grad=False)
        self.obj_cov=nn.Parameter(torch.eye(hidden_dim, device=device), requires_grad=False)
        self.inv_obj_cov=nn.Parameter(torch.eye(hidden_dim, device=device), requires_grad=False)
        self.device=device
        self.hidden_dim=hidden_dim
            
    def update_params(self,x):
        out=self.flatten(x).detach()
        obj_mean=out.mean(dim=0)
        obj_cov=torch.cov(out.T)
        self.obj_mean.data = self.obj_mean*(1-self.momentum) + self.momentum*obj_mean
        self.obj_cov.data = self.obj_cov*(1-self.momentum) + self.momentum*obj_cov
        return
    
    def update_icov(self):
        self.inv_obj_cov.data = torch.pinverse(self.obj_cov.detach().cpu(), rcond=1e-6).to(self.device)
        return
        
    def mahalanobis(self, x):
        out=self.flatten(x)
        delta = out - self.obj_mean
        m = (delta * torch.matmul(self.inv_obj_cov, delta.T).T).sum(dim=-1)
        return m.unflatten(0, x.shape[:2])
    
    def set_momentum(self, m):
        self.momentum=m
        return
    
    def forward(self, x):
        if self.training:
            self.update_params(x)
        return self.mahalanobis(x)


class DeformableDETR(nn.Module):
    """ This is the Deformable DETR module that performs object detection """
    def __init__(self, backbone, transformer, num_classes, num_queries, num_feature_levels,
                 aux_loss=True, with_box_refine=False, two_stage=False,
                 # [FDR] BEGIN optional Fine-grained Distribution Refinement (D-FINE style)
                 use_fdr=False, reg_max=32, reg_scale=4.0, fdr_decoder_refine=True
                 # [FDR] END
                 ):
        """ Initializes the model.
        Parameters:
            backbone: torch module of the backbone to be used. See backbone.py
            transformer: torch module of the transformer architecture. See transformer.py
            num_classes: number of object classes
            num_queries: number of object queries, ie detection slot. This is the maximal number of objects
                         DETR can detect in a single image. For COCO, we recommend 100 queries.
            aux_loss: True if auxiliary decoding losses (loss at each decoder layer) are to be used.
            with_box_refine: iterative bounding box refinement
            two_stage: two-stage Deformable DETR
            use_fdr: [FDR] if True, decode boxes from edge distributions (Stage-2)
            reg_max / reg_scale: [FDR] distribution bins / weighting curvature
            fdr_decoder_refine: [FDR] feed FDR boxes into next-layer attention refs
        """
        super().__init__()
        self.num_queries = num_queries
        self.transformer = transformer
        hidden_dim = transformer.d_model
        # [FDR]
        self.use_fdr = use_fdr
        self.reg_max = reg_max
        self.reg_scale = reg_scale
        self.fdr_decoder_refine = bool(use_fdr and fdr_decoder_refine)
        
        self.class_embed = nn.Linear(hidden_dim, num_classes)
        self.bbox_embed = MLP(hidden_dim, hidden_dim, 4, 3)
        self.prob_obj_head = ProbObjectnessHead(hidden_dim)

        self.num_feature_levels = num_feature_levels
        if not two_stage:
            self.query_embed = nn.Embedding(num_queries, hidden_dim*2)
        if num_feature_levels > 1:
            num_backbone_outs = len(backbone.strides)
            input_proj_list = []
            for _ in range(num_backbone_outs):
                in_channels = backbone.num_channels[_]
                input_proj_list.append(nn.Sequential(
                    nn.Conv2d(in_channels, hidden_dim, kernel_size=1),
                    nn.GroupNorm(32, hidden_dim),
                ))
            for _ in range(num_feature_levels - num_backbone_outs):
                input_proj_list.append(nn.Sequential(
                    nn.Conv2d(in_channels, hidden_dim, kernel_size=3, stride=2, padding=1),
                    nn.GroupNorm(32, hidden_dim),
                ))
                in_channels = hidden_dim
            self.input_proj = nn.ModuleList(input_proj_list)
        else:
            self.input_proj = nn.ModuleList([
                nn.Sequential(
                    nn.Conv2d(backbone.num_channels[0], hidden_dim, kernel_size=1),
                    nn.GroupNorm(32, hidden_dim),
                )])
        self.backbone = backbone
        self.aux_loss = aux_loss
        self.with_box_refine = with_box_refine
        self.two_stage = two_stage

        prior_prob = 0.01
        bias_value = -math.log((1 - prior_prob) / prior_prob)
        self.class_embed.bias.data = torch.ones(num_classes) * bias_value
        nn.init.constant_(self.bbox_embed.layers[-1].weight.data, 0)
        nn.init.constant_(self.bbox_embed.layers[-1].bias.data, 0)
        for proj in self.input_proj:
            nn.init.xavier_uniform_(proj[0].weight, gain=1)
            nn.init.constant_(proj[0].bias, 0)

        # if two-stage, the last class_embed and bbox_embed is for region proposal generation
        num_pred = (transformer.decoder.num_layers + 1) if two_stage else transformer.decoder.num_layers
        # [FDR] classic iterative refine conflicts with FDR decoder refine — prefer FDR when both requested
        use_classic_iter_refine = with_box_refine and not self.fdr_decoder_refine
        if use_classic_iter_refine:
            self.class_embed = _get_clones(self.class_embed, num_pred)
            self.bbox_embed = _get_clones(self.bbox_embed, num_pred)
            self.prob_obj_head =  _get_clones(self.prob_obj_head, num_pred)
            nn.init.constant_(self.bbox_embed[0].layers[-1].bias.data[2:], -2.0)
            # hack implementation for iterative bounding box refinement
            self.transformer.decoder.bbox_embed = self.bbox_embed
        else:
            nn.init.constant_(self.bbox_embed.layers[-1].bias.data[2:], -2.0)
            self.class_embed = nn.ModuleList([self.class_embed for _ in range(num_pred)])
            self.bbox_embed = nn.ModuleList([self.bbox_embed for _ in range(num_pred)])
            self.prob_obj_head = nn.ModuleList([self.prob_obj_head for _ in range(num_pred)])
            self.transformer.decoder.bbox_embed = None
        if two_stage:
            # hack implementation for two-stage
            self.transformer.decoder.class_embed = self.class_embed
            for box_embed in self.bbox_embed:
                nn.init.constant_(box_embed.layers[-1].bias.data[2:], 0.0)

        # [FDR] BEGIN — distribution head (inactive unless use_fdr=True)
        # Classic bbox_embed is kept as the *initial* box predictor at layer 0.
        # Subsequent layers residual-refine corner logits, then Integral→distance2bbox.
        # Stage-4.1: always clone per-layer FDR heads (no shared module across layers).
        if self.use_fdr:
            from .fdr import FDRHead, Integral
            fdr_head = FDRHead(hidden_dim, reg_max=reg_max)
            self.fdr_head = _get_clones(fdr_head, num_pred)
            self.fdr_integral = Integral(reg_max)
            self.register_buffer('fdr_up', torch.ones(1))
            # Wire decoder-side refine (D-FINE-like reference updates)
            if self.fdr_decoder_refine:
                dec = self.transformer.decoder
                dec.fdr_decoder_refine = True
                dec.fdr_head = self.fdr_head
                dec.fdr_integral = self.fdr_integral
                dec.fdr_bbox_init = self.bbox_embed[0]
                dec.fdr_up = self.fdr_up
                dec.reg_max = reg_max
                dec.reg_scale = reg_scale
                print('[FDR] decoder refine ON: FDR boxes update next-layer references; '
                      f'independent fdr_head x{num_pred}')
            else:
                print(f'[FDR] decoder refine OFF: post-hoc FDR decode only; independent fdr_head x{num_pred}')
        else:
            self.fdr_head = None
            self.fdr_integral = None
        # [FDR] END

    def forward(self, samples: NestedTensor):
        """ The forward expects a NestedTensor, which consists of:
               - samples.tensor: batched images, of shape [batch_size x 3 x H x W]
               - samples.mask: a binary mask of shape [batch_size x H x W], containing 1 on padded pixels

            It returns a dict with the following elements:
               - "pred_logits": the classification logits (including no-object) for all queries.
                                Shape= [batch_size x num_queries x (num_classes + 1)]
               - "pred_boxes": The normalized boxes coordinates for all queries, represented as
                               (center_x, center_y, height, width). These values are normalized in [0, 1],
                               relative to the size of each individual image (disregarding possible padding).
                               See PostProcess for information on how to retrieve the unnormalized bounding box.
               - "aux_outputs": Optional, only returned when auxilary losses are activated. It is a list of
                                dictionnaries containing the two above keys for each decoder layer.
        """
        if not isinstance(samples, NestedTensor):
            samples = nested_tensor_from_tensor_list(samples)
        features, pos = self.backbone(samples)

        srcs = []
        masks = []
        for l, feat in enumerate(features):
            src, mask = feat.decompose()
            srcs.append(self.input_proj[l](src))
            masks.append(mask)
            assert mask is not None
        if self.num_feature_levels > len(srcs):
            _len_srcs = len(srcs)
            for l in range(_len_srcs, self.num_feature_levels):
                if l == _len_srcs:
                    src = self.input_proj[l](features[-1].tensors)
                else:
                    src = self.input_proj[l](srcs[-1])
                m = samples.mask
                mask = F.interpolate(m[None].float(), size=src.shape[-2:]).to(torch.bool)[0]
                pos_l = self.backbone[1](NestedTensor(src, mask)).to(src.dtype)
                srcs.append(src)
                masks.append(mask)
                pos.append(pos_l)

        query_embeds = None
        if not self.two_stage:
            query_embeds = self.query_embed.weight
        hs, init_reference, inter_references, enc_outputs_class, enc_outputs_coord_unact = self.transformer(srcs, masks, pos, query_embeds)

        outputs_classes = []
        outputs_coords = []
        outputs_objectnesses = []
        # [FDR]
        outputs_corners = []
        init_boxes = None
        prev_corners = None

        # [FDR] if decoder refine ran, reuse its boxes/corners (heads already applied inside decoder)
        dec = self.transformer.decoder
        fdr_from_decoder = (
            self.use_fdr and self.fdr_decoder_refine
            and getattr(dec, 'fdr_inter_boxes', None) is not None
        )

        for lvl in range(hs.shape[0]):
            outputs_class = self.class_embed[lvl](hs[lvl])
            outputs_objectness = self.prob_obj_head[lvl](hs[lvl])

            if fdr_from_decoder:
                # [FDR] boxes/corners already computed during attention refine
                outputs_coord = dec.fdr_inter_boxes[lvl]
                outputs_corners.append(dec.fdr_inter_corners[lvl])
                if lvl == 0:
                    init_boxes = dec.fdr_init_boxes
            else:
                if lvl == 0:
                    reference = init_reference
                else:
                    reference = inter_references[lvl - 1]
                reference = inverse_sigmoid(reference)

                # ----- original 4-D box branch (still used as FDR layer-0 initial box) -----
                tmp = self.bbox_embed[lvl](hs[lvl])
                if reference.shape[-1] == 4:
                    tmp += reference
                else:
                    assert reference.shape[-1] == 2
                    tmp[..., :2] += reference
                outputs_coord_classic = tmp.sigmoid()

                # [FDR] BEGIN — post-hoc decode (ablation: --no_fdr_decoder_refine)
                if self.use_fdr:
                    from .fdr import weighting_function, distance2bbox
                    if lvl == 0:
                        init_boxes = outputs_coord_classic
                        corners = self.fdr_head[lvl](hs[lvl])
                    else:
                        corners = self.fdr_head[lvl](hs[lvl]) + prev_corners
                    prev_corners = corners
                    project = weighting_function(self.reg_max, self.fdr_up, self.reg_scale)
                    dist = self.fdr_integral(corners, project)
                    outputs_coord = distance2bbox(init_boxes, dist, self.reg_scale)
                    outputs_corners.append(corners)
                else:
                    # original PROB / Deformable DETR path
                    outputs_coord = outputs_coord_classic
                # [FDR] END

            outputs_classes.append(outputs_class)
            outputs_coords.append(outputs_coord)
            outputs_objectnesses.append(outputs_objectness)
            
        outputs_class = torch.stack(outputs_classes)
        outputs_coord = torch.stack(outputs_coords)
        outputs_objectness = torch.stack(outputs_objectnesses)

        out = {'pred_logits': outputs_class[-1], 'pred_boxes': outputs_coord[-1], 'pred_obj':outputs_objectness[-1]}

        # [FDR] expose corners + initial boxes for FGL
        if self.use_fdr:
            outputs_corner = torch.stack(outputs_corners)
            out['pred_corners'] = outputs_corner[-1]
            out['pred_boxes_init'] = init_boxes

        if self.aux_loss:
            if self.use_fdr:
                out['aux_outputs'] = self._set_aux_loss(
                    outputs_class, outputs_coord, outputs_objectness,
                    outputs_corners=outputs_corner, init_boxes=init_boxes)
            else:
                out['aux_outputs'] = self._set_aux_loss(outputs_class, outputs_coord, outputs_objectness)

        if self.two_stage:
            enc_outputs_coord = enc_outputs_coord_unact.sigmoid()
            out['enc_outputs'] = {'pred_logits': enc_outputs_class, 'pred_boxes': enc_outputs_coord}
        return out

    @torch.jit.unused
    def _set_aux_loss(self, outputs_class, outputs_coord, objectness,
                      outputs_corners=None, init_boxes=None):
        # this is a workaround to make torchscript happy, as torchscript
        # doesn't support dictionary with non-homogeneous values, such
        # as a dict having both a Tensor and a list.
        # [FDR] optional corners / init boxes for aux FGL
        if outputs_corners is None:
            return [{'pred_logits': a, 'pred_obj': b, 'pred_boxes': c}
                    for a, b, c in zip(outputs_class[:-1], objectness[:-1], outputs_coord[:-1])]
        return [
            {
                'pred_logits': a,
                'pred_obj': b,
                'pred_boxes': c,
                'pred_corners': d,
                'pred_boxes_init': init_boxes,
            }
            for a, b, c, d in zip(
                outputs_class[:-1], objectness[:-1], outputs_coord[:-1], outputs_corners[:-1]
            )
        ]


class SetCriterion(nn.Module):
    """ This class computes the loss for DETR.
    The process happens in two steps:
        1) we compute hungarian assignment between ground truth boxes and the outputs of the model
        2) we supervise each pair of matched ground-truth / prediction (supervise class and box)
    """
    def __init__(self, num_classes, matcher, weight_dict, losses, invalid_cls_logits, hidden_dim,
                 focal_alpha=0.25, empty_weight=0.1,
                 # [FDR]
                 use_fdr=False, reg_max=32, reg_scale=4.0,
                 # [GO-LSD]
                 use_golsd=False, golsd_temp=5.0,
                 # [LQC]
                 use_lqc=False):
        """ Create the criterion.
        Parameters:
            num_classes: number of object categories, omitting the special no-object category
            matcher: module able to compute a matching between targets and proposals
            weight_dict: dict containing as key the names of the losses and as values their relative weight.
            losses: list of all the losses to be applied. See get_loss for list of available losses.
            focal_alpha: alpha in Focal Loss
            use_fdr: [FDR] enable Fine-Grained Localization loss
            use_golsd: [GO-LSD] enable DDF self-distillation (requires use_fdr)
        """
        super().__init__()
        self.num_classes = num_classes
        self.matcher = matcher
        self.weight_dict = weight_dict
        self.losses = losses
        self.focal_alpha = focal_alpha
        
        self.empty_weight=empty_weight
        # [FDR] BEGIN
        self.use_fdr = use_fdr
        self.reg_max = reg_max
        self.reg_scale = reg_scale
        if use_fdr:
            from .fdr import FGLLoss
            self.fgl_loss_fn = FGLLoss(reg_max=reg_max, reg_scale=reg_scale)
            self.register_buffer('fdr_up', torch.ones(1))
        else:
            self.fgl_loss_fn = None
        # [FDR] END
        # [GO-LSD] BEGIN
        self.use_golsd = bool(use_golsd and use_fdr)
        if self.use_golsd:
            from .fdr import GOLSDLoss
            self.golsd_loss_fn = GOLSDLoss(temperature=golsd_temp, reg_max=reg_max)
        else:
            self.golsd_loss_fn = None
        # [GO-LSD] END
        # [LQC] calibrate entropy concentration q toward matched IoU
        self.use_lqc = bool(use_lqc and use_fdr)
        self.invalid_cls_logits = invalid_cls_logits
        self.min_obj=-hidden_dim*math.log(0.9)


    def loss_labels(self, outputs, targets, indices, num_boxes, log=True):
        """Classification loss (NLL)
        targets dicts must contain the key "labels" containing a tensor of dim [nb_target_boxes]
        """
        assert 'pred_logits' in outputs
        temp_src_logits = outputs['pred_logits'].clone()
        temp_src_logits[:,:, self.invalid_cls_logits] = -10e10
        src_logits = temp_src_logits
        
        idx = self._get_src_permutation_idx(indices)
        target_classes_o = torch.cat([t["labels"][J] for t, (_, J) in zip(targets, indices)])
        
        target_classes = torch.full(src_logits.shape[:2], self.num_classes-1, dtype=torch.int64, device=src_logits.device)
        target_classes[idx] = target_classes_o
        target_classes_onehot = torch.zeros([src_logits.shape[0], src_logits.shape[1], src_logits.shape[2]],
                                            dtype=src_logits.dtype, layout=src_logits.layout, device=src_logits.device)

        target_classes_onehot.scatter_(2, target_classes.unsqueeze(-1), 1)

        loss_ce = sigmoid_focal_loss(src_logits, target_classes_onehot, num_boxes, alpha=self.focal_alpha, 
                                     num_classes=self.num_classes, empty_weight=self.empty_weight) * src_logits.shape[1]

        losses = {'loss_ce': loss_ce}

        if log:
            # TODO this should probably be a separate loss, not hacked in this one here
            losses['class_error'] = 100 - accuracy(src_logits[idx], target_classes_o)[0]
        return losses

    @torch.no_grad()
    def loss_cardinality(self, outputs, targets, indices, num_boxes):
        """ Compute the cardinality error, ie the absolute error in the number of predicted non-empty boxes
        This is not really a loss, it is intended for logging purposes only. It doesn't propagate gradients
        """
        pred_logits = outputs['pred_logits']
        device = pred_logits.device
        tgt_lengths = torch.as_tensor([len(v["labels"]) for v in targets], device=device)
        # Count the number of predictions that are NOT "no-object" (which is the last class)
        card_pred = (pred_logits.argmax(-1) != pred_logits.shape[-1] - 1).sum(1)
        card_err = F.l1_loss(card_pred.float(), tgt_lengths.float())
        losses = {'cardinality_error': card_err}
        return losses

    def loss_boxes(self, outputs, targets, indices, num_boxes):
        """Compute the losses related to the bounding boxes, the L1 regression loss and the GIoU loss
           targets dicts must contain the key "boxes" containing a tensor of dim [nb_target_boxes, 4]
           The target boxes are expected in format (center_x, center_y, h, w), normalized by the image size.
        """
        assert 'pred_boxes' in outputs
        idx = self._get_src_permutation_idx(indices)
        src_boxes = outputs['pred_boxes'][idx]
        target_boxes = torch.cat([t['boxes'][i] for t, (_, i) in zip(targets, indices)], dim=0)

        loss_bbox = F.l1_loss(src_boxes, target_boxes, reduction='none')

        losses = {}
        losses['loss_bbox'] = loss_bbox.sum() / num_boxes

        loss_giou = 1 - torch.diag(box_ops.generalized_box_iou(
            box_ops.box_cxcywh_to_xyxy(src_boxes),
            box_ops.box_cxcywh_to_xyxy(target_boxes)))
        losses['loss_giou'] = loss_giou.sum() / num_boxes
        return losses

    def loss_masks(self, outputs, targets, indices, num_boxes):
        """Compute the losses related to the masks: the focal loss and the dice loss.
           targets dicts must contain the key "masks" containing a tensor of dim [nb_target_boxes, h, w]
        """
        assert "pred_masks" in outputs

        src_idx = self._get_src_permutation_idx(indices)
        tgt_idx = self._get_tgt_permutation_idx(indices)

        src_masks = outputs["pred_masks"]

        # TODO use valid to mask invalid areas due to padding in loss
        target_masks, valid = nested_tensor_from_tensor_list([t["masks"] for t in targets]).decompose()
        target_masks = target_masks.to(src_masks)

        src_masks = src_masks[src_idx]
        # upsample predictions to the target size
        src_masks = interpolate(src_masks[:, None], size=target_masks.shape[-2:],
                                mode="bilinear", align_corners=False)
        src_masks = src_masks[:, 0].flatten(1)

        target_masks = target_masks[tgt_idx].flatten(1)

        losses = {
            "loss_mask": seg_sigmoid_focal_loss(src_masks, target_masks, num_boxes),
            "loss_dice": dice_loss(src_masks, target_masks, num_boxes),
        }
        return losses
    
    def loss_obj_likelihood(self, outputs, targets, indices, num_boxes):
        assert "pred_obj" in outputs
        idx = self._get_src_permutation_idx(indices)
        pred_obj = outputs["pred_obj"][idx]
        return  {'loss_obj_ll': torch.clamp(pred_obj, min=self.min_obj).sum()/ num_boxes}

    # [FDR] BEGIN — Fine-Grained Localization on matched queries
    def loss_fgl(self, outputs, targets, indices, num_boxes):
        """Supervise FDR corner distributions vs GT edges (relative to init boxes)."""
        if 'pred_corners' not in outputs or 'pred_boxes_init' not in outputs:
            device = outputs['pred_boxes'].device
            return {'loss_fgl': torch.zeros((), device=device)}

        idx = self._get_src_permutation_idx(indices)
        if idx[0].numel() == 0:
            return {'loss_fgl': outputs['pred_corners'].sum() * 0.0}

        src_corners = outputs['pred_corners'][idx]
        src_ref = outputs['pred_boxes_init'][idx]
        target_boxes = torch.cat([t['boxes'][i] for t, (_, i) in zip(targets, indices)], dim=0)
        target_xyxy = box_ops.box_cxcywh_to_xyxy(target_boxes)
        loss = self.fgl_loss_fn(
            src_corners, src_ref, target_xyxy, weight=None, up=self.fdr_up
        )
        return {'loss_fgl': loss}
    # [FDR] END

    # [LQC] BEGIN — soft BCE between distribution concentration and matched IoU
    def loss_lqc(self, outputs, targets, indices, num_boxes):
        """Pull entropy box confidence q toward detached matched IoU."""
        if 'pred_corners' not in outputs or 'pred_boxes' not in outputs:
            device = outputs['pred_boxes'].device
            return {'loss_lqc': torch.zeros((), device=device)}

        idx = self._get_src_permutation_idx(indices)
        if idx[0].numel() == 0:
            return {'loss_lqc': outputs['pred_corners'].sum() * 0.0}

        src_corners = outputs['pred_corners'][idx]
        q = box_quality_from_corners(
            src_corners.unsqueeze(0), reg_max=self.reg_max, mode='entropy'
        ).squeeze(0)
        src_boxes = outputs['pred_boxes'][idx]
        target_boxes = torch.cat([t['boxes'][i] for t, (_, i) in zip(targets, indices)], dim=0)
        iou = torch.diag(box_ops.box_iou(
            box_ops.box_cxcywh_to_xyxy(src_boxes),
            box_ops.box_cxcywh_to_xyxy(target_boxes),
        )[0]).detach().clamp(0.0, 1.0)
        q = q.clamp(1e-6, 1.0 - 1e-6)
        loss = -(iou * q.log() + (1.0 - iou) * (1.0 - q).log()).mean()
        return {'loss_lqc': loss}
    # [LQC] END

    # [GO-LSD] BEGIN — DDF on student corners vs final-layer teacher
    def loss_ddf(self, outputs, targets, indices, num_boxes,
                 teacher_corners=None, teacher_logits=None):
        """Decoupled Distillation Focal loss (shallow ← final corner distributions)."""
        if self.golsd_loss_fn is None or 'pred_corners' not in outputs:
            device = outputs['pred_boxes'].device
            return {'loss_ddf': torch.zeros((), device=device)}
        if teacher_corners is None or teacher_logits is None:
            return {'loss_ddf': outputs['pred_corners'].sum() * 0.0}

        idx = self._get_src_permutation_idx(indices)
        matched_ious = None
        if idx[0].numel() > 0:
            src_boxes = outputs['pred_boxes'][idx]
            target_boxes = torch.cat([t['boxes'][i] for t, (_, i) in zip(targets, indices)], dim=0)
            ious = torch.diag(box_ops.box_iou(
                box_ops.box_cxcywh_to_xyxy(src_boxes),
                box_ops.box_cxcywh_to_xyxy(target_boxes),
            )[0])
            matched_ious = ious.detach()

        return self.golsd_loss_fn.compute_loss(
            pred_corners=outputs['pred_corners'],
            teacher_corners=teacher_corners,
            teacher_logits=teacher_logits,
            matched_idx=idx,
            matched_ious=matched_ious,
            invalid_cls_logits=self.invalid_cls_logits,
        )
    # [GO-LSD] END

    def _get_src_permutation_idx(self, indices):
        # permute predictions following indices
        batch_idx = torch.cat([torch.full_like(src, i) for i, (src, _) in enumerate(indices)])
        src_idx = torch.cat([src for (src, _) in indices])
        return batch_idx, src_idx

    def _get_tgt_permutation_idx(self, indices):
        # permute targets following indices
        batch_idx = torch.cat([torch.full_like(tgt, i) for i, (_, tgt) in enumerate(indices)])
        tgt_idx = torch.cat([tgt for (_, tgt) in indices])
        return batch_idx, tgt_idx

    def get_loss(self, loss, outputs, targets, indices, num_boxes, **kwargs):
        loss_map = {
            'labels': self.loss_labels,
            'cardinality': self.loss_cardinality,
            'boxes': self.loss_boxes,
            'obj_likelihood': self.loss_obj_likelihood,
            'masks': self.loss_masks,
            # [FDR]
            'fgl': self.loss_fgl,
            # [LQC]
            'lqc': self.loss_lqc,
        }
        assert loss in loss_map, f'do you really want to compute {loss} loss?'
        return loss_map[loss](outputs, targets, indices, num_boxes, **kwargs)

    def forward(self, outputs, targets):
        """ This performs the loss computation.
        Parameters:
             outputs: dict of tensors, see the output specification of the model for the format
             targets: list of dicts, such that len(targets) == batch_size.
                      The expected keys in each dict depends on the losses applied, see each loss' doc
        """
        # Matcher only needs logits/boxes; drop obj + FDR extras from the matching view
        outputs_without_aux = {
            k: v for k, v in outputs.items()
            if k not in ('aux_outputs', 'enc_outputs', 'pred_obj', 'pred_corners', 'pred_boxes_init')
        }

        # Retrieve the matching between the outputs of the last layer and the targets
        indices = self.matcher(outputs_without_aux, targets)

        # Compute the average number of target boxes accross all nodes, for normalization purposes
        num_boxes = sum(len(t["labels"]) for t in targets)
        num_boxes = torch.as_tensor([num_boxes], dtype=torch.float, device=next(iter(outputs.values())).device)
        if is_dist_avail_and_initialized():
            torch.distributed.all_reduce(num_boxes)
        num_boxes = torch.clamp(num_boxes / get_world_size(), min=1).item()

        # [GO-LSD] cache per-layer matches; optional union set for boxes/FGL
        cached_indices = []
        indices_aux_list = []
        if 'aux_outputs' in outputs:
            for aux_outputs in outputs['aux_outputs']:
                indices_aux = self.matcher(aux_outputs, targets)
                cached_indices.append(indices_aux)
                indices_aux_list.append(indices_aux)

        if self.use_golsd and self.golsd_loss_fn is not None and indices_aux_list:
            from .fdr import GOLSDLoss
            indices_go = GOLSDLoss.get_go_indices(indices, indices_aux_list)
            num_boxes_go = sum(len(x[0]) for x in indices_go)
            num_boxes_go = torch.as_tensor(
                [num_boxes_go], dtype=torch.float, device=next(iter(outputs.values())).device
            )
            if is_dist_avail_and_initialized():
                torch.distributed.all_reduce(num_boxes_go)
            num_boxes_go = torch.clamp(num_boxes_go / get_world_size(), min=1).item()
        else:
            indices_go = indices
            num_boxes_go = num_boxes

        # Compute all the requested losses (final layer)
        losses = {}
        for loss in self.losses:
            kwargs = {}
            # [GO-LSD] boxes + FGL use matching union when enabled
            if self.use_golsd and loss in ('boxes', 'fgl'):
                losses.update(self.get_loss(loss, outputs, targets, indices_go, num_boxes_go, **kwargs))
            else:
                losses.update(self.get_loss(loss, outputs, targets, indices, num_boxes, **kwargs))

        teacher_corners = outputs.get('pred_corners', None)
        teacher_logits = outputs.get('pred_logits', None)

        # In case of auxiliary losses, we repeat this process with the output of each intermediate layer.
        if 'aux_outputs' in outputs:
            for i, aux_outputs in enumerate(outputs['aux_outputs']):
                indices_i = cached_indices[i]
                for loss in self.losses:
                    if loss == 'masks':
                        # Intermediate masks losses are too costly to compute, we ignore them.
                        continue
                    kwargs = {}
                    if loss == 'labels':
                        # Logging is enabled only for the last layer
                        kwargs['log'] = False
                    if self.use_golsd and loss in ('boxes', 'fgl'):
                        l_dict = self.get_loss(
                            loss, aux_outputs, targets, indices_go, num_boxes_go, **kwargs)
                    else:
                        l_dict = self.get_loss(
                            loss, aux_outputs, targets, indices_i, num_boxes, **kwargs)
                    l_dict = {k + f'_{i}': v for k, v in l_dict.items()}
                    losses.update(l_dict)

                # [GO-LSD] DDF: distill final corners into earlier layers
                if self.use_golsd and teacher_corners is not None and 'pred_corners' in aux_outputs:
                    ddf_indices = indices_go if self.use_golsd else indices_i
                    l_ddf = self.loss_ddf(
                        aux_outputs, targets, ddf_indices, num_boxes_go,
                        teacher_corners=teacher_corners, teacher_logits=teacher_logits,
                    )
                    losses.update({k + f'_{i}': v for k, v in l_ddf.items()})

        if 'enc_outputs' in outputs:
            enc_outputs = outputs['enc_outputs']
            bin_targets = copy.deepcopy(targets)
            for bt in bin_targets:
                bt['labels'] = torch.zeros_like(bt['labels'])
            indices = self.matcher(enc_outputs, bin_targets)
            for loss in self.losses:
                if loss == 'masks':
                    # Intermediate masks losses are too costly to compute, we ignore them.
                    continue
                # [FDR] encoder proposals have no corner distributions
                if loss == 'fgl':
                    continue
                kwargs = {}
                if loss == 'labels':
                    # Logging is enabled only for the last layer
                    kwargs['log'] = False
                l_dict = self.get_loss(loss, enc_outputs, bin_targets, indices, num_boxes, **kwargs)
                l_dict = {k + f'_enc': v for k, v in l_dict.items()}
                losses.update(l_dict)

        return losses


class PostProcess(nn.Module):
    """ This module converts the model's output into the format expected by the coco api"""
    def __init__(self, invalid_cls_logits, temperature=1, pred_per_im=100,
                 box_quality_gate=False, box_quality_replace_obj=False,
                 box_quality_gamma=1.0, box_quality_mode='peak', reg_max=32,
                 box_quality_fusion='mul', box_quality_tau=0.5):
        super().__init__()
        self.temperature=temperature
        self.invalid_cls_logits=invalid_cls_logits
        self.pred_per_im=pred_per_im
        # OW score gate: fuse q(box) with cls×obj (inference-only; needs pred_corners)
        self.box_quality_gate = bool(box_quality_gate)
        # Ablation: score ∝ cls × q(box)^gamma  (drop objectness; test only)
        self.box_quality_replace_obj = bool(box_quality_replace_obj)
        self.box_quality_gamma = float(box_quality_gamma)
        self.box_quality_mode = box_quality_mode
        self.reg_max = int(reg_max)
        self.box_quality_fusion = box_quality_fusion
        self.box_quality_tau = float(box_quality_tau)

    def _box_quality(self, outputs):
        corners = outputs.get('pred_corners', None)
        if corners is None:
            raise RuntimeError(
                'box quality scoring requires outputs["pred_corners"] '
                '(enable --use_fdr so FDR corner logits are exposed).')
        q = box_quality_from_corners(corners, reg_max=self.reg_max, mode=self.box_quality_mode)
        if self.box_quality_gamma != 1.0:
            q = q.clamp_min(1e-6).pow(self.box_quality_gamma)
        return q

    def _fuse_obj_q(self, obj_prob, q):
        """Fuse objectness [B,Q,1] with box quality [B,Q] → factor [B,Q,1]."""
        q = q.unsqueeze(-1)
        if self.box_quality_fusion == 'mul':
            return obj_prob * q
        if self.box_quality_fusion == 'soft':
            # milder: keep floor τ so q cannot fully dominate ranking
            tau = min(max(self.box_quality_tau, 0.0), 1.0)
            return obj_prob * (tau + (1.0 - tau) * q)
        if self.box_quality_fusion == 'objcond':
            # apply q only where objectness is high: (1-obj)+obj*q
            return obj_prob * ((1.0 - obj_prob) + obj_prob * q)
        raise ValueError(f'unknown box_quality_fusion: {self.box_quality_fusion}')

    @torch.no_grad()
    def forward(self, outputs, target_sizes):
        """ Perform the computation
        Parameters:
            outputs: raw outputs of the model
            target_sizes: tensor of dimension [batch_size x 2] containing the size of each images of the batch
                          For evaluation, this must be the original image size (before any data augmentation)
                          For visualization, this should be the image size after data augment, but before padding
        """        
        out_logits, pred_obj, out_bbox = outputs['pred_logits'], outputs['pred_obj'], outputs['pred_boxes']
        out_logits[:,:, self.invalid_cls_logits] = -10e10

        assert len(out_logits) == len(target_sizes)
        assert target_sizes.shape[1] == 2

        cls_prob = out_logits.sigmoid()

        # Ablation: replace objectness with box quality q  →  score = cls × q
        if self.box_quality_replace_obj:
            q = self._box_quality(outputs)
            prob = cls_prob * q.unsqueeze(-1)
        else:
            obj_prob = torch.exp(-self.temperature*pred_obj).unsqueeze(-1)
            if self.box_quality_gate:
                q = self._box_quality(outputs)
                prob = cls_prob * self._fuse_obj_q(obj_prob, q)
            else:
                prob = obj_prob * cls_prob

        topk_values, topk_indexes = torch.topk(prob.view(out_logits.shape[0], -1), self.pred_per_im, dim=1)
        scores = topk_values
        
        topk_boxes = topk_indexes // out_logits.shape[2]
        labels = topk_indexes % out_logits.shape[2]
        boxes = box_ops.box_cxcywh_to_xyxy(out_bbox)
        boxes = torch.gather(boxes, 1, topk_boxes.unsqueeze(-1).repeat(1,1,4))
        
        img_h, img_w = target_sizes.unbind(1)
        scale_fct = torch.stack([img_w, img_h, img_w, img_h], dim=1)
        boxes = boxes * scale_fct[:, None, :]
        results = [{'scores': s, 'labels': l, 'boxes': b} for s, l, b in zip(scores, labels, boxes)]
        return results


class MLP(nn.Module):
    """ Very simple multi-layer perceptron (also called FFN)"""

    def __init__(self, input_dim, hidden_dim, output_dim, num_layers):
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(nn.Linear(n, k) for n, k in zip([input_dim] + h, h + [output_dim]))

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if i < self.num_layers - 1 else layer(x)
        return x
    
    
class ExemplarSelection(nn.Module):
    def __init__(self, args, num_classes, matcher, invalid_cls_logits, temperature=1):
        super().__init__()
        self.num_classes = num_classes
        self.matcher = matcher
        self.num_seen_classes = args.PREV_INTRODUCED_CLS + args.CUR_INTRODUCED_CLS
        self.invalid_cls_logits=invalid_cls_logits
        self.temperature=temperature
        print(f'running with exemplar_replay_selection')   
              
            
    def calc_energy_per_image(self, outputs, targets, indices):
        out_logits, pred_obj = outputs['pred_logits'], outputs['pred_obj']
        out_logits[:, :, self.invalid_cls_logits] = -10e10

        torch.exp(-self.temperature*pred_obj).unsqueeze(-1)
        logit_dist = torch.exp(-self.temperature*pred_obj).unsqueeze(-1)
        prob = logit_dist*out_logits.sigmoid()

        image_sorted_scores = {}
        for i in range(len(targets)):
            image_sorted_scores[''.join([chr(int(c)) for c in targets[i]['org_image_id']])] = {'labels':targets[i]['labels'].cpu().numpy(),"scores": prob[i,indices[i][0],targets[i]['labels']].detach().cpu().numpy()}
        return [image_sorted_scores]

    def forward(self, samples, outputs, targets):
        # drop obj + FDR extras (same keys as SetCriterion matching view)
        outputs_without_aux = {
            k: v for k, v in outputs.items()
            if k not in ('aux_outputs', 'enc_outputs', 'pred_obj',
                         'pred_corners', 'pred_boxes_init')
        }
        indices = self.matcher(outputs_without_aux, targets)       
        return self.calc_energy_per_image(outputs, targets, indices)


def build(args):
    num_classes = args.num_classes
    invalid_cls_logits = list(range(args.PREV_INTRODUCED_CLS+args.CUR_INTRODUCED_CLS, num_classes-1))
    print("Invalid class range: " + str(invalid_cls_logits))
    
    device = torch.device(args.device)
    
    backbone = build_backbone(args)
    transformer = build_deforamble_transformer(args)
    
    # [FDR] flags (default off → original PROB)
    use_fdr = getattr(args, 'use_fdr', False)
    reg_max = getattr(args, 'reg_max', 32)
    reg_scale = getattr(args, 'reg_scale', 4.0)
    fgl_loss_coef = getattr(args, 'fgl_loss_coef', 0.15)
    fdr_decoder_refine = getattr(args, 'fdr_decoder_refine', True)
    # [GO-LSD]
    use_golsd = getattr(args, 'use_golsd', False)
    golsd_temp = getattr(args, 'golsd_temp', 5.0)
    ddf_loss_coef = getattr(args, 'ddf_loss_coef', 1.5)
    if use_golsd and not use_fdr:
        print('[GO-LSD] WARNING: --use_golsd ignored because --use_fdr is off')
        use_golsd = False
    use_lqc = getattr(args, 'use_lqc', False)
    lqc_loss_coef = getattr(args, 'lqc_loss_coef', 1.0)
    if use_lqc and not use_fdr:
        print('[LQC] WARNING: --use_lqc ignored because --use_fdr is off')
        use_lqc = False

    model = DeformableDETR(
        backbone,
        transformer,
        num_classes=num_classes,
        num_queries=args.num_queries,
        num_feature_levels=args.num_feature_levels,
        aux_loss=args.aux_loss,
        with_box_refine=args.with_box_refine,
        two_stage=args.two_stage,
        # [FDR]
        use_fdr=use_fdr,
        reg_max=reg_max,
        reg_scale=reg_scale,
        fdr_decoder_refine=fdr_decoder_refine,
    )
    
    if args.masks:
        model = DETRsegm(model, freeze_detr=(args.frozen_weights is not None))
        
    matcher = build_matcher(args)
    weight_dict = {'loss_ce': args.cls_loss_coef, 'loss_bbox': args.bbox_loss_coef, 'loss_giou': args.giou_loss_coef, 'loss_obj_ll': args.obj_loss_coef}
    # [FDR]
    if use_fdr:
        weight_dict['loss_fgl'] = fgl_loss_coef
        print(f'[FDR] enabled: reg_max={reg_max}, reg_scale={reg_scale}, fgl_loss_coef={fgl_loss_coef}')
    # [GO-LSD] DDF only appears on aux layers (suffix _i); still register base key for clarity
    if use_golsd:
        weight_dict['loss_ddf'] = ddf_loss_coef
        print(f'[GO-LSD] enabled: temp={golsd_temp}, ddf_loss_coef={ddf_loss_coef} '
              f'(union match for boxes/FGL; DDF on aux layers)')
    if use_lqc:
        weight_dict['loss_lqc'] = lqc_loss_coef
        print(f'[LQC] enabled: lqc_loss_coef={lqc_loss_coef}')
    
    if args.masks:
        weight_dict["loss_mask"] = args.mask_loss_coef
        weight_dict["loss_dice"] = args.dice_loss_coef
    # TODO this is a hack
    if args.aux_loss:
        aux_weight_dict = {}
        for i in range(args.dec_layers - 1):
            aux_weight_dict.update({k + f'_{i}': v for k, v in weight_dict.items()})
        aux_weight_dict.update({k + f'_enc': v for k, v in weight_dict.items()})
        weight_dict.update(aux_weight_dict)

    losses = ['labels', 'boxes', 'cardinality','obj_likelihood']
    if args.masks:
        losses += ["masks"]
    # [FDR]
    if use_fdr:
        losses.append('fgl')
    if use_lqc:
        losses.append('lqc')
    # [GO-LSD] loss_ddf is computed explicitly in forward (not via self.losses list)

        
    criterion = SetCriterion(
        num_classes, matcher, weight_dict, losses, invalid_cls_logits, args.hidden_dim,
        focal_alpha=args.focal_alpha,
        # [FDR]
        use_fdr=use_fdr, reg_max=reg_max, reg_scale=reg_scale,
        # [GO-LSD]
        use_golsd=use_golsd, golsd_temp=golsd_temp,
        use_lqc=use_lqc,
    )
    criterion.to(device)
    box_quality_gate = getattr(args, 'box_quality_gate', False)
    box_quality_replace_obj = getattr(args, 'box_quality_replace_obj', False)
    if box_quality_gate and box_quality_replace_obj:
        raise ValueError('Use only one of --box_quality_gate and --box_quality_replace_obj')
    fusion = getattr(args, 'box_quality_fusion', 'mul')
    tau = getattr(args, 'box_quality_tau', 0.5)
    postprocessors = {'bbox': PostProcess(
        invalid_cls_logits,
        temperature=args.obj_temp / args.hidden_dim,
        box_quality_gate=box_quality_gate,
        box_quality_replace_obj=box_quality_replace_obj,
        box_quality_gamma=getattr(args, 'box_quality_gamma', 1.0),
        box_quality_mode=getattr(args, 'box_quality_mode', 'peak'),
        reg_max=getattr(args, 'reg_max', 32),
        box_quality_fusion=fusion,
        box_quality_tau=tau,
    )}
    if box_quality_replace_obj:
        print(f'[Ablation] REPLACE objectness with q_box: mode={getattr(args, "box_quality_mode", "peak")}, '
              f'gamma={getattr(args, "box_quality_gamma", 1.0)} (score = cls × q_box^gamma)')
    elif box_quality_gate:
        print(f'[OW-Gate] fusion={fusion}, mode={getattr(args, "box_quality_mode", "peak")}, '
              f'gamma={getattr(args, "box_quality_gamma", 1.0)}, tau={tau}')
    exemplar_selection = ExemplarSelection(args, num_classes, matcher, invalid_cls_logits, temperature=args.obj_temp/args.hidden_dim)
    if args.masks:
        postprocessors['segm'] = PostProcessSegm()
        if args.dataset_file == "coco_panoptic":
            is_thing_map = {i: i <= 90 for i in range(201)}
            postprocessors["panoptic"] = PostProcessPanoptic(is_thing_map, threshold=0.85)

    return model, criterion, postprocessors, exemplar_selection
