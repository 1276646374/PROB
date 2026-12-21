#!/usr/bin/env python
"""Compare q-IoU calibration between a control dump and an LQC dump."""
import argparse
import json
from pathlib import Path

import numpy as np


def _corr(x, y):
    if len(x) < 2:
        return float('nan')
    pearson = float(np.corrcoef(x, y)[0, 1])
    rx = x.argsort().argsort().astype(np.float64)
    ry = y.argsort().argsort().astype(np.float64)
    spearman = float(np.corrcoef(rx, ry)[0, 1])
    return pearson, spearman


def summarize(npz_path):
    z = np.load(npz_path)
    iou = z['iou']
    q = z['q']
    unk = z['is_unk'].astype(bool)
    out = {}
    for name, mask in (('known', ~unk), ('unknown', unk), ('all', np.ones(len(iou), dtype=bool))):
        x = q[mask]
        y = iou[mask]
        pearson, spearman = _corr(x, y)
        order = np.argsort(y)
        n = len(y)
        quintiles = []
        for i in range(5):
            sl = order[i * n // 5:(i + 1) * n // 5]
            quintiles.append({
                'q_mean': float(x[sl].mean()) if len(sl) else float('nan'),
                'iou_mean': float(y[sl].mean()) if len(sl) else float('nan'),
                'n': int(len(sl)),
            })
        q_means = [item['q_mean'] for item in quintiles]
        mono = all(q_means[i] <= q_means[i + 1] + 1e-12 for i in range(4))
        hi = x >= 0.55
        out[name] = {
            'n': int(mask.sum()),
            'pearson': pearson,
            'spearman': spearman,
            'mae_abs_q_iou': float(np.mean(np.abs(x - y))),
            'q_mean': float(x.mean()),
            'iou_mean': float(y.mean()),
            'iou_median': float(np.median(y)),
            'hit50': float((y >= 0.5).mean()),
            'hit75': float((y >= 0.75).mean()),
            'q_ge_055_and_iou_lt_050': float(((x >= 0.55) & (y < 0.5)).mean()),
            'among_q_ge_055_iou_lt_050': float((y[hi] < 0.5).mean()) if hi.any() else float('nan'),
            'quintile_q_increasing': mono,
            'quintiles': quintiles,
            'quintile_q_span': float(q_means[-1] - q_means[0]),
        }
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--control', required=True)
    p.add_argument('--lqc', required=True)
    p.add_argument('--out', required=True)
    args = p.parse_args()
    report = {
        'control': summarize(args.control),
        'lqc': summarize(args.lqc),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
