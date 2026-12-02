#!/usr/bin/env python
"""Diagnose whether the same object gets multiple high-score class boxes at test time.

Two views:
  A) Same query: multiple classes with high score on one query (sigmoid multi-label).
  B) Same GT: multiple predicted boxes (IoU>=thr) with different labels & high score.

Usage:
  python tools/diag_multiclass_same_obj.py --resume PATH --max_images 200 --score_thr 0.2
"""
import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import util.misc as utils
from datasets import build_dataset
from models import build_model
from util.box_ops import box_cxcywh_to_xyxy, box_iou


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument('--resume', required=True)
    p.add_argument('--dataset', default='TOWOD')
    p.add_argument('--data_root', default='./data/OWOD')
    p.add_argument('--test_set', default='owod_all_task_test')
    p.add_argument('--PREV_INTRODUCED_CLS', type=int, default=0)
    p.add_argument('--CUR_INTRODUCED_CLS', type=int, default=20)
    p.add_argument('--num_classes', type=int, default=81)
    p.add_argument('--model_type', default='prob')
    p.add_argument('--obj_temp', type=float, default=1.3)
    p.add_argument('--batch_size', type=int, default=2)
    p.add_argument('--num_workers', type=int, default=2)
    p.add_argument('--device', default='cuda')
    p.add_argument('--max_images', type=int, default=200)
    p.add_argument('--score_thr', type=float, default=0.2)
    p.add_argument('--iou_thr', type=float, default=0.5)
    p.add_argument('--pred_per_im', type=int, default=100)
    p.add_argument('--out', default='exps/smoke_2ep/multiclass_same_obj.json')
    # unused but required by build
    p.add_argument('--backbone', default='dino_resnet50')
    p.add_argument('--dilation', action='store_true')
    p.add_argument('--position_embedding', default='sine')
    p.add_argument('--position_embedding_scale', type=float, default=6.283185307179586)
    p.add_argument('--num_feature_levels', type=int, default=4)
    p.add_argument('--enc_layers', type=int, default=6)
    p.add_argument('--dec_layers', type=int, default=6)
    p.add_argument('--dim_feedforward', type=int, default=1024)
    p.add_argument('--hidden_dim', type=int, default=256)
    p.add_argument('--dropout', type=float, default=0.1)
    p.add_argument('--nheads', type=int, default=8)
    p.add_argument('--num_queries', type=int, default=100)
    p.add_argument('--dec_n_points', type=int, default=4)
    p.add_argument('--enc_n_points', type=int, default=4)
    p.add_argument('--masks', action='store_true')
    p.add_argument('--aux_loss', default=True)
    p.add_argument('--with_box_refine', action='store_true')
    p.add_argument('--two_stage', action='store_true')
    p.add_argument('--set_cost_class', type=float, default=2)
    p.add_argument('--set_cost_bbox', type=float, default=5)
    p.add_argument('--set_cost_giou', type=float, default=2)
    p.add_argument('--cls_loss_coef', type=float, default=2)
    p.add_argument('--bbox_loss_coef', type=float, default=5)
    p.add_argument('--giou_loss_coef', type=float, default=2)
    p.add_argument('--focal_alpha', type=float, default=0.25)
    p.add_argument('--obj_loss_coef', type=float, default=8e-4)
    p.add_argument('--nc_loss_coef', type=float, default=2)
    p.add_argument('--unmatched_boxes', action='store_true')
    p.add_argument('--NC_branch', action='store_true')
    p.add_argument('--featdim', type=int, default=1024)
    p.add_argument('--top_unk', type=int, default=5)
    p.add_argument('--bbox_thresh', type=float, default=0.3)
    p.add_argument('--unk_conf_w', type=float, default=1.0)
    p.add_argument('--invalid_cls_logits', action='store_true')
    p.add_argument('--lr_backbone', type=float, default=2e-5)
    p.add_argument('--train_set', default='owod_t1_train')
    return p.parse_args()


@torch.no_grad()
def main():
    args = get_args()
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

    model, criterion, postprocessors, _ = build_model(args)
    ckpt = torch.load(args.resume, map_location='cpu')
    model.load_state_dict(ckpt['model'], strict=False)
    model.to(device)
    model.eval()
    post = postprocessors['bbox']

    dataset = build_dataset(image_set='test', args=args)
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, collate_fn=utils.collate_fn)

    # A) same-query multi-class
    q_multi = 0
    q_total = 0
    q_top2_both = 0
    q_examples = []

    # B) same-GT multi-label preds
    gt_total = 0
    gt_multi_cls = 0
    gt_cls_counts = []  # num distinct pred labels per GT (among matches)
    gt_examples = []

    # C) among PostProcess topk: same query index appearing with >1 label
    topk_dup_query_imgs = 0
    topk_imgs = 0
    topk_dup_pairs = 0

    n_seen = 0
    for samples, targets in loader:
        samples = samples.to(device)
        outputs = model(samples)
        logits = outputs['pred_logits']  # [B,Q,C]
        pred_obj = outputs['pred_obj']
        boxes_cxcywh = outputs['pred_boxes']

        invalid = post.invalid_cls_logits
        logits = logits.clone()
        logits[:, :, invalid] = -1e10
        obj_prob = torch.exp(-post.temperature * pred_obj).unsqueeze(-1)
        prob = obj_prob * logits.sigmoid()  # [B,Q,C]
        B, Q, C = prob.shape

        # --- A ---
        for b in range(B):
            for q in range(Q):
                scores_q, cls_q = prob[b, q].topk(2)
                q_total += 1
                if scores_q[0].item() >= args.score_thr and scores_q[1].item() >= args.score_thr:
                    q_top2_both += 1
                    q_multi += 1
                    if len(q_examples) < 20:
                        q_examples.append({
                            'img': int(targets[b]['image_id']),
                            'query': q,
                            'cls': [int(cls_q[0]), int(cls_q[1])],
                            'scores': [float(scores_q[0]), float(scores_q[1])],
                        })

        # PostProcess topk duplicate query
        results = post(outputs, torch.stack([t['orig_size'] for t in targets]).to(device))
        # reconstruct query ids like PostProcess
        flat = prob.view(B, -1)
        topk_v, topk_i = torch.topk(flat, args.pred_per_im, dim=1)
        topk_q = topk_i // C
        topk_c = topk_i % C

        for b in range(B):
            topk_imgs += 1
            qs = topk_q[b].tolist()
            cs = topk_c[b].tolist()
            ss = topk_v[b].tolist()
            # query -> set of classes above thr
            from collections import defaultdict
            q2c = defaultdict(list)
            for qi, ci, si in zip(qs, cs, ss):
                if si >= args.score_thr:
                    q2c[qi].append((ci, si))
            dups = {qi: v for qi, v in q2c.items() if len({c for c, _ in v}) > 1}
            if dups:
                topk_dup_query_imgs += 1
                topk_dup_pairs += sum(len(v) for v in dups.values())

        # --- B: match GT ---
        boxes = box_cxcywh_to_xyxy(boxes_cxcywh)
        for b in range(B):
            t = targets[b]
            gt_boxes = box_cxcywh_to_xyxy(t['boxes'].to(device))
            # scale GT from padded size to same space as pred (normalized) — both cxcywh normalized
            if gt_boxes.numel() == 0:
                continue
            # use normalized boxes for IoU
            pred_boxes_b = boxes[b]  # [Q,4] normalized
            # For each GT, among ALL (q,c) with score>=thr, count distinct labels with IoU>=thr
            # Efficient: for each query box, compute IoU with all GT
            ious, _ = box_iou(pred_boxes_b, gt_boxes)  # [Q, G]
            for g in range(gt_boxes.shape[0]):
                gt_total += 1
                labels_hit = set()
                best = []
                for q in range(Q):
                    if ious[q, g].item() < args.iou_thr:
                        continue
                    # classes above thr for this query
                    sc, cl = prob[b, q].topk(min(5, C))
                    for s, c in zip(sc.tolist(), cl.tolist()):
                        if s < args.score_thr:
                            continue
                        if c in invalid:
                            continue
                        labels_hit.add(int(c))
                        best.append((int(c), float(s), float(ious[q, g])))
                nlab = len(labels_hit)
                gt_cls_counts.append(nlab)
                if nlab >= 2:
                    gt_multi_cls += 1
                    if len(gt_examples) < 30:
                        gt_examples.append({
                            'img': int(t['image_id']),
                            'gt_label': int(t['labels'][g]),
                            'n_pred_labels': nlab,
                            'pred_labels': sorted(labels_hit),
                            'matches': sorted(best, key=lambda x: -x[1])[:8],
                        })

        n_seen += B
        if n_seen >= args.max_images:
            break

    out = {
        'ckpt': args.resume,
        'max_images': n_seen,
        'score_thr': args.score_thr,
        'iou_thr': args.iou_thr,
        'A_same_query': {
            'queries': q_total,
            'top2_both_ge_thr': q_top2_both,
            'rate': q_top2_both / max(q_total, 1),
            'examples': q_examples[:10],
        },
        'B_same_gt_multi_class_preds': {
            'gt_boxes': gt_total,
            'gt_with_ge2_pred_labels': gt_multi_cls,
            'rate': gt_multi_cls / max(gt_total, 1),
            'mean_n_pred_labels': float(sum(gt_cls_counts) / max(len(gt_cls_counts), 1)),
            'examples': gt_examples[:15],
        },
        'C_topk_same_query_multi_label': {
            'images': topk_imgs,
            'images_with_dup_query_labels': topk_dup_query_imgs,
            'rate': topk_dup_query_imgs / max(topk_imgs, 1),
        },
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
