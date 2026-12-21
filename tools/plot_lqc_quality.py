#!/usr/bin/env python
"""Task-1 localization-quality figures for OW-DR vs OW-DR+LQC.

Figures separate ranking agreement from numerical calibration:
1. q-IoU scatter, known and unknown separately.
2. Mean q in five IoU rank groups.
3. Reliability diagrams of binned q against mean IoU.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
CONTROL = ROOT / "paper_assets/stats/FDR_t1.npz"
LQC = ROOT / "paper_assets/stats/LQC_t1.npz"
OUT = ROOT / "docs/figures"
STATS = ROOT / "paper_assets/stats/LQC_t1_quality_figures.json"

COLOR = {
    "OW-DR": "#D06A1B",
    "OW-DR + LQC": "#6C4C9A",
}


def load(path):
    z = np.load(path)
    unk = z["is_unk"].astype(bool)
    return {
        "known": {"q": z["q"][~unk], "iou": z["iou"][~unk]},
        "unknown": {"q": z["q"][unk], "iou": z["iou"][unk]},
    }


def corr(x, y):
    pearson = float(np.corrcoef(x, y)[0, 1])
    rx = x.argsort().argsort().astype(np.float64)
    ry = y.argsort().argsort().astype(np.float64)
    spearman = float(np.corrcoef(rx, ry)[0, 1])
    return pearson, spearman


def quintiles(q, iou):
    order = np.argsort(iou)
    n = len(iou)
    rows = []
    for i in range(5):
        sl = order[i * n // 5:(i + 1) * n // 5]
        rows.append({
            "q_mean": float(q[sl].mean()),
            "q_sem": float(q[sl].std(ddof=1) / np.sqrt(len(sl))),
            "iou_mean": float(iou[sl].mean()),
            "n": int(len(sl)),
        })
    return rows


def reliability(q, iou, edges):
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        if hi == edges[-1]:
            mask = (q >= lo) & (q <= hi)
        else:
            mask = (q >= lo) & (q < hi)
        if mask.sum() < 30:
            continue
        rows.append({
            "lo": float(lo),
            "hi": float(hi),
            "n": int(mask.sum()),
            "q_mean": float(q[mask].mean()),
            "iou_mean": float(iou[mask].mean()),
            "gap": float(q[mask].mean() - iou[mask].mean()),
        })
    return rows


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.labelsize": 11,
        "axes.titlesize": 11,
        "legend.fontsize": 9,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def save(fig, stem):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_scatter(data, stats):
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 6.6), sharex=True, sharey=True)
    methods = [("OW-DR", data["OW-DR"]), ("OW-DR + LQC", data["OW-DR + LQC"])]
    splits = [("known", "Known"), ("unknown", "Unknown")]
    for r, (method, pack) in enumerate(methods):
        for c, (split, title) in enumerate(splits):
            ax = axes[r, c]
            q = pack[split]["q"]
            iou = pack[split]["iou"]
            ax.scatter(
                iou, q, s=5, alpha=0.14, c=COLOR[method],
                linewidths=0, rasterized=True,
            )
            ax.plot([0, 1], [0, 1], color="0.35", lw=1.0, ls="--", label=r"$q=\mathrm{IoU}$")
            item = stats[method][split]
            ax.text(
                0.04, 0.96,
                f"Pearson {item['pearson']:.3f}\nSpearman {item['spearman']:.3f}",
                transform=ax.transAxes, va="top", ha="left", fontsize=8.5,
                bbox={"facecolor": "white", "edgecolor": "0.85", "pad": 3},
            )
            if r == 0:
                ax.set_title(title)
            if c == 0:
                ax.set_ylabel(f"{method}\nLocalization confidence $q$")
            if r == 1:
                ax.set_xlabel("Matched IoU")
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.set_aspect("equal", adjustable="box")
    fig.tight_layout()
    save(fig, "fig_lqc_q_iou_scatter")


def plot_quintile(stats):
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.3), sharey=True)
    xs = np.arange(1, 6)
    for ax, split, title in (
        (axes[0], "known", "Known"),
        (axes[1], "unknown", "Unknown"),
    ):
        for method in ("OW-DR", "OW-DR + LQC"):
            rows = stats[method][split]["quintiles"]
            ys = [row["q_mean"] for row in rows]
            ye = [row["q_sem"] for row in rows]
            ax.errorbar(
                xs, ys, yerr=ye, marker="o", lw=1.6, ms=5,
                color=COLOR[method], label=method, capsize=2,
            )
        ax.set_title(title)
        ax.set_xlabel("IoU rank group, low to high")
        ax.set_xticks(xs)
        ax.set_xticklabels(["Q1", "Q2", "Q3", "Q4", "Q5"])
        ax.set_ylim(0.30, 0.90)
    axes[0].set_ylabel(r"Mean localization confidence $q$")
    axes[1].legend(frameon=False, loc="upper left")
    fig.tight_layout()
    save(fig, "fig_lqc_iou_quintile")


def plot_reliability(stats):
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 6.4), sharex=True)
    for c, (split, title) in enumerate((("known", "Known"), ("unknown", "Unknown"))):
        ax = axes[0, c]
        gap = axes[1, c]
        ax.plot([0, 1], [0, 1], color="0.35", lw=1.0, ls="--", label=r"$q=\mathrm{IoU}$")
        gap.axhline(0.0, color="0.35", lw=1.0, ls="--")
        for method in ("OW-DR", "OW-DR + LQC"):
            rows = stats[method][split]["reliability"]
            qx = [row["q_mean"] for row in rows]
            iy = [row["iou_mean"] for row in rows]
            ax.plot(qx, iy, marker="o", ms=4.5, lw=1.6, color=COLOR[method], label=method)
            gap.plot(
                qx, [row["gap"] for row in rows],
                marker="o", ms=4.5, lw=1.6, color=COLOR[method], label=method,
            )
        item_a = stats["OW-DR"][split]
        item_b = stats["OW-DR + LQC"][split]
        ax.set_title(title)
        ax.text(
            0.04, 0.96,
            "MAE $|q-\\mathrm{IoU}|$\n"
            f"OW-DR {item_a['mae']:.3f}\n"
            f"LQC {item_b['mae']:.3f}",
            transform=ax.transAxes, va="top", ha="left", fontsize=8,
            bbox={"facecolor": "white", "edgecolor": "0.85", "pad": 3},
        )
        ax.set_xlim(0.10, 0.95)
        ax.set_ylim(0.0, 1.0)
        gap.set_xlabel(r"Mean $q$ in bin")
        gap.set_ylim(-0.45, 0.55)
        if c == 0:
            ax.set_ylabel(r"Mean matched IoU")
            gap.set_ylabel(r"Mean $q$ $-$ mean IoU")
    axes[0, 0].legend(frameon=False, loc="lower right")
    fig.tight_layout()
    save(fig, "fig_lqc_reliability")


def main():
    style()
    raw = {
        "OW-DR": load(CONTROL),
        "OW-DR + LQC": load(LQC),
    }
    edges = np.linspace(0.0, 1.0, 11)
    stats = {}
    for method, pack in raw.items():
        stats[method] = {}
        for split in ("known", "unknown"):
            q = pack[split]["q"]
            iou = pack[split]["iou"]
            pearson, spearman = corr(q, iou)
            stats[method][split] = {
                "n": int(len(q)),
                "pearson": pearson,
                "spearman": spearman,
                "mae": float(np.mean(np.abs(q - iou))),
                "bias_q_minus_iou": float(np.mean(q - iou)),
                "q_mean": float(q.mean()),
                "iou_mean": float(iou.mean()),
                "quintiles": quintiles(q, iou),
                "reliability": reliability(q, iou, edges),
            }
    STATS.write_text(json.dumps(stats, indent=2))
    plot_scatter(raw, stats)
    plot_quintile(stats)
    plot_reliability(stats)
    print(json.dumps({
        method: {
            split: {
                "pearson": round(stats[method][split]["pearson"], 3),
                "spearman": round(stats[method][split]["spearman"], 3),
                "mae": round(stats[method][split]["mae"], 3),
                "bias": round(stats[method][split]["bias_q_minus_iou"], 3),
            }
            for split in ("known", "unknown")
        }
        for method in stats
    }, indent=2))
    print("wrote", OUT / "fig_lqc_q_iou_scatter.png")
    print("wrote", OUT / "fig_lqc_iou_quintile.png")
    print("wrote", OUT / "fig_lqc_reliability.png")


if __name__ == "__main__":
    main()
