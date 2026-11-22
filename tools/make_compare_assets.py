# -*- coding: utf-8 -*-
"""Build comparison assets (markdown tables + PNG figures) from the CSV metric files."""
import csv
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs", "compare")


def load(name):
    with open(os.path.join(OUT, name), encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def stats(rows):
    d = [float(r["psnr_converse"]) - float(r["psnr_dncnn"]) for r in rows]
    return {
        "better": sum(1 for x in d if x > 1e-4),
        "tie": sum(1 for x in d if abs(x) <= 1e-4),
        "worse": sum(1 for x in d if x < -1e-4),
        "max_gain": max(d),
        "max_loss": min(d),
        "mean_gain": float(np.mean(d)),
    }


set12 = load("set12_sigma25_metrics.csv")
bsd68 = load("bsd68_sigma25_metrics.csv")


def avg(rows, k):
    return float(np.mean([float(r[k]) for r in rows]))


# ---------------------------------------------------------------- table
lines = ["| 数据集 | 方法 | 平均 PSNR (dB) | 平均 SSIM |", "|---|---|---|---|"]
for name, rows in (("Set12", set12), ("BSD68", bsd68)):
    lines.append("| {} | Noisy (σ=25) | {:.2f} | — |".format(name, avg(rows, "psnr_noisy")))
    lines.append("| {} | DnCNN | {:.2f} | {:.4f} |".format(name, avg(rows, "psnr_dncnn"), avg(rows, "ssim_dncnn")))
    lines.append("| {} | Converse-DnCNN | **{:.2f}** | **{:.4f}** |".format(
        name, avg(rows, "psnr_converse"), avg(rows, "ssim_converse")))
print("\n".join(lines))

d12, d68 = stats(set12), stats(bsd68)
print("\nSet12  : 提升 {} / 持平 {} / 退步 {} | 平均 {:+.3f} dB | 最大 {:+.3f} / {:+.3f} dB".format(
    d12["better"], d12["tie"], d12["worse"], d12["mean_gain"], d12["max_gain"], d12["max_loss"]))
print("BSD68  : 提升 {} / 持平 {} / 退步 {} | 平均 {:+.3f} dB | 最大 {:+.3f} / {:+.3f} dB".format(
    d68["better"], d68["tie"], d68["worse"], d68["mean_gain"], d68["max_gain"], d68["max_loss"]))

# ---------------------------------------------------------------- figure 1: averages
fig, ax = plt.subplots(figsize=(6.4, 4.2))
labels = ["Set12", "BSD68"]
data = {
    "Noisy": [avg(set12, "psnr_noisy"), avg(bsd68, "psnr_noisy")],
    "DnCNN": [avg(set12, "psnr_dncnn"), avg(bsd68, "psnr_dncnn")],
    "Converse-DnCNN": [avg(set12, "psnr_converse"), avg(bsd68, "psnr_converse")],
}
colors = ["#9aa0a6", "#4c78a8", "#e45756"]
x = np.arange(len(labels))
w = 0.26
for i, (k, v) in enumerate(data.items()):
    bars = ax.bar(x + (i - 1) * w, v, w, label=k, color=colors[i])
    for b, val in zip(bars, v):
        ax.text(b.get_x() + b.get_width() / 2, val + 0.15, "{:.2f}".format(val),
                ha="center", va="bottom", fontsize=8.5)
ax.set_xticks(x, labels)
ax.set_ylabel("PSNR (dB)")
ax.set_ylim(0, 37)
ax.set_title("Gaussian denoising, sigma = 25 (grayscale)")
ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=3)
ax.grid(axis="y", alpha=0.25)
fig.tight_layout()
p1 = os.path.join(OUT, "fig_avg_psnr.png")
fig.savefig(p1, dpi=200, bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- figure 2: per-image (sorted)
fig, ax = plt.subplots(figsize=(9.0, 3.8))
dn = np.array([float(r["psnr_dncnn"]) for r in bsd68])
cv = np.array([float(r["psnr_converse"]) for r in bsd68])
order = np.argsort(dn)
idx = np.arange(len(order))
ax.plot(idx, dn[order], "o-", ms=2.2, lw=1.0, color="#4c78a8", label="DnCNN")
ax.plot(idx, cv[order], "o-", ms=2.2, lw=1.0, color="#e45756", label="Converse-DnCNN")
ax.set_xlabel("BSD68 image index (sorted by DnCNN PSNR)")
ax.set_ylabel("PSNR (dB)")
ax.set_title("Per-image PSNR, BSD68, sigma = 25")
ax.grid(alpha=0.25)
ax.legend(frameon=False, fontsize=9)
fig.tight_layout()
p2 = os.path.join(OUT, "fig_per_image_psnr.png")
fig.savefig(p2, dpi=200, bbox_inches="tight")
plt.close(fig)

print("\nFIGURE -> {}".format(p1))
print("FIGURE -> {}".format(p2))
