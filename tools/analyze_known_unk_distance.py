#!/usr/bin/env python
"""Compare ProbObjectness distance of known vs unknown GTs.

distance = pred_obj = ||BN(query_feat)||^2
"""
import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import util.misc as utils
from datasets.coco import make_coco_transforms
from datasets.torchvision_datasets.open_world import OWDetection
from models import build_model
from util.box_ops import box_cxcywh_to_xyxy, box_iou


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument('--resume', default='exps/MOWODB/PROB/t1/checkpoint0040.pth')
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
    p.add_argument('--iou_thr', type=float, default=0.5,
                    help='Keep matched pairs with IoU >= thr; 0 disables filter')
    p.add_argument('--out', default='exps/MOWODB/PROB/t1/known_unk_distance.json')
    # unused but required by build
    p.add_argument('--dataset_file', default='coco')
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
    # [FDR] / [GO-LSD] — must match how the ckpt was trained
    p.add_argument('--use_fdr', action='store_true')
    p.add_argument('--reg_max', type=int, default=32)
    p.add_argument('--reg_scale', type=float, default=4.0)
    p.add_argument('--fgl_loss_coef', type=float, default=0.15)
    p.add_argument('--use_golsd', action='store_true')
    p.add_argument('--golsd_temp', type=float, default=5.0)
    p.add_argument('--ddf_loss_coef', type=float, default=1.5)
    return p.parse_args()


def summarize(xs):
    if not xs:
        return {'n': 0}
    t = torch.tensor(xs, dtype=torch.float64)
    return {
        'n': len(xs),
        'mean': float(t.mean()),
        'median': float(t.median()),
        'p25': float(t.quantile(0.25)),
        'p75': float(t.quantile(0.75)),
        'std': float(t.std(unbiased=False)),
    }


@torch.no_grad()
def main():
    args = get_args()
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

    model, criterion, _, _ = build_model(args, mode=args.model_type)
    ckpt = torch.load(args.resume, map_location='cpu')
    model.load_state_dict(ckpt['model'], strict=False)
    model.to(device)
    model.eval()

    dataset = OWDetection(
        args, args.data_root,
        image_set=args.test_set,
        dataset=args.dataset,
        transforms=make_coco_transforms(args.test_set),
    )
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, collate_fn=utils.collate_fn,
    )

    matcher = criterion.matcher
    unk_id = args.num_classes - 1

    known_dists, unk_dists = [], []
    n_seen = 0

    for samples, targets in loader:
        samples = samples.to(device)
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        outputs = model(samples)
        pred_obj = outputs['pred_obj']
        pred_boxes = outputs['pred_boxes']

        outputs_for_match = {
            k: v for k, v in outputs.items()
            if k not in ('aux_outputs', 'enc_outputs', 'pred_obj',
                         'pred_corners', 'pred_boxes_init')
        }
        indices = matcher(outputs_for_match, targets)

        for b, (src, tgt) in enumerate(indices):
            src = src.to(device)
            tgt = tgt.to(device)
            if src.numel() == 0:
                continue

            if args.iou_thr > 0:
                pb = box_cxcywh_to_xyxy(pred_boxes[b, src])
                gb = box_cxcywh_to_xyxy(targets[b]['boxes'][tgt])
                ious = box_iou(pb, gb)[0].diag()
                keep = ious >= args.iou_thr
                src, tgt = src[keep], tgt[keep]
                if src.numel() == 0:
                    continue

            d = pred_obj[b, src]
            labels = targets[b]['labels'][tgt]
            is_unk = labels == unk_id

            known_dists.extend(d[~is_unk].detach().cpu().tolist())
            unk_dists.extend(d[is_unk].detach().cpu().tolist())

        n_seen += len(targets)
        if n_seen >= args.max_images:
            break

    out = {
        'ckpt': args.resume,
        'PREV': args.PREV_INTRODUCED_CLS,
        'CUR': args.CUR_INTRODUCED_CLS,
        'unk_id': unk_id,
        'iou_thr': args.iou_thr,
        'n_images': n_seen,
        'known': summarize(known_dists),
        'unknown': summarize(unk_dists),
    }

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
