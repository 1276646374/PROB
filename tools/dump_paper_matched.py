#!/usr/bin/env python
"""Dump Hungarian-matched localization / score statistics on the full OW test set."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import util.misc as utils
from tools.paper_common import build_test_dataset, default_args, entropy_q, fuse_objcond, load_model
from util.box_ops import box_cxcywh_to_xyxy, box_iou


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--resume', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--use_fdr', action='store_true')
    p.add_argument('--batch_size', type=int, default=4)
    p.add_argument('--num_workers', type=int, default=4)
    p.add_argument('--max_images', type=int, default=0, help='0 = all')
    p.add_argument('--device', default='cuda')
    return p.parse_args()


@torch.no_grad()
def main():
    cli = parse_args()
    args = default_args(use_fdr=cli.use_fdr, device=cli.device)
    device = torch.device(cli.device if torch.cuda.is_available() else 'cpu')
    model, criterion, _ = load_model(args, cli.resume, device)
    dataset = build_test_dataset(args)
    loader = DataLoader(
        dataset, batch_size=cli.batch_size, shuffle=False,
        num_workers=cli.num_workers, collate_fn=utils.collate_fn,
    )

    matcher = criterion.matcher
    unk_id = args.num_classes - 1
    known_n = args.PREV_INTRODUCED_CLS + args.CUR_INTRODUCED_CLS
    invalid = list(range(known_n, args.num_classes - 1))
    temperature = args.obj_temp / args.hidden_dim

    recs = {
        'iou': [], 'obj': [], 'q': [], 'cls_gt': [], 'cls_max_known': [],
        'score_nogate': [], 'score_objcond': [], 'is_unk': [], 'image_id': [],
    }

    n_seen = 0
    for samples, targets in loader:
        samples = samples.to(device)
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
        outputs = model(samples)

        logits = outputs['pred_logits'].clone()
        logits[:, :, invalid] = -1e10
        obj = torch.exp(-temperature * outputs['pred_obj'])
        cls_prob = logits.sigmoid()
        q = entropy_q(outputs, reg_max=args.reg_max)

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
            pb = box_cxcywh_to_xyxy(outputs['pred_boxes'][b, src])
            gb = box_cxcywh_to_xyxy(targets[b]['boxes'][tgt])
            ious = box_iou(pb, gb)[0].diag()
            labels = targets[b]['labels'][tgt]
            is_unk = labels == unk_id
            o = obj[b, src]
            qb = q[b, src] if q is not None else torch.full_like(o, float('nan'))
            cls_max = cls_prob[b, src, :known_n].max(dim=-1).values
            cls_gt = []
            for i, lab in enumerate(labels.tolist()):
                if lab == unk_id:
                    cls_gt.append(cls_max[i])
                else:
                    cls_gt.append(cls_prob[b, src[i], lab])
            cls_gt = torch.stack(cls_gt)
            s_ng = cls_gt * o
            if q is not None:
                s_oc = cls_gt * fuse_objcond(o, qb)
            else:
                s_oc = s_ng
            img_id = int(targets[b]['image_id'].item())
            recs['iou'].extend(ious.detach().cpu().tolist())
            recs['obj'].extend(o.detach().cpu().tolist())
            recs['q'].extend(qb.detach().cpu().tolist())
            recs['cls_gt'].extend(cls_gt.detach().cpu().tolist())
            recs['cls_max_known'].extend(cls_max.detach().cpu().tolist())
            recs['score_nogate'].extend(s_ng.detach().cpu().tolist())
            recs['score_objcond'].extend(s_oc.detach().cpu().tolist())
            recs['is_unk'].extend(is_unk.detach().cpu().tolist())
            recs['image_id'].extend([img_id] * int(src.numel()))

        n_seen += len(targets)
        if n_seen % 500 < cli.batch_size:
            print(f'[dump] {n_seen}/{len(dataset)} images, {len(recs["iou"])} matches', flush=True)
        if cli.max_images and n_seen >= cli.max_images:
            break

    arr = {k: np.asarray(v) for k, v in recs.items()}
    out = Path(cli.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **arr)

    known = ~arr['is_unk'].astype(bool)
    unk = arr['is_unk'].astype(bool)

    def stats(x):
        x = np.asarray(x, dtype=np.float64)
        x = x[np.isfinite(x)]
        if x.size == 0:
            return {'n': 0}
        return {
            'n': int(x.size),
            'mean': float(x.mean()),
            'median': float(np.median(x)),
            'p25': float(np.percentile(x, 25)),
            'p75': float(np.percentile(x, 75)),
            'hit50': float((x >= 0.5).mean()),
            'hit75': float((x >= 0.75).mean()),
        }

    summary = {
        'ckpt': cli.resume,
        'use_fdr': bool(cli.use_fdr),
        'n_images': n_seen,
        'known_iou': stats(arr['iou'][known]),
        'unknown_iou': stats(arr['iou'][unk]),
        'known_obj': stats(arr['obj'][known]),
        'unknown_obj': stats(arr['obj'][unk]),
        'known_q': stats(arr['q'][known]),
        'unknown_q': stats(arr['q'][unk]),
    }
    with open(out.with_suffix('.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
