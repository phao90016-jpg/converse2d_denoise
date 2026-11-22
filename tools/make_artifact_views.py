# -*- coding: utf-8 -*-
"""
Artifact-focused visual comparison: DnCNN vs Converse-DnCNN.

Why the plain side-by-side is useless here: the two outputs differ by 0.2-0.5 dB,
which is invisible at 1:1. Two encodings that DO expose it:

1. FLAT REGION, CONTRAST-STRETCHED
   A near-constant patch (sky/wall). Display range is squeezed to the patch's own
   grey span (a few levels), so each 1-grey step becomes a visible plateau.
   -> DnCNN keeps low-frequency mottling, Converse over-smooths ("waxy" look).
2. EDGE REGION, 6x NEAREST ZOOM
   -> shows edge crispness / ringing.

Plus amplified |out-GT| maps (x8) for magnitude, and an animated flip for the flat
patch (open the .gif in any image viewer).

Usage:
  conda run -n converse2d python tools/make_artifact_views.py --images 02 12 --gif
"""

import argparse
import os
import sys

import cv2
import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "repo", "ConverseNet"))
sys.path.insert(0, os.path.join(ROOT, "tools"))

from compare_dncnn_vs_converse import DnCNN, build_converse, run_model  # noqa: E402
from utils.utils_image import calculate_psnr  # noqa: E402

OUT = os.path.join(ROOT, "outputs", "artifacts")


def imread_gray(path):
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)


def pick_flats(gt, win=48, stride=8, inside=8):
    """Window with the smallest GT local std = visually flattest area."""
    h, w = gt.shape
    best = None
    for y in range(inside, h - win - inside, stride):
        for x in range(inside, w - win - inside, stride):
            s = float(gt[y:y + win, x:x + win].std())
            if best is None or s < best[0]:
                best = (s, y, x)
    return best


def pick_edges(gt, win=64, stride=8, inside=8):
    """Window with the strongest gradient energy = most edge content."""
    gx = cv2.Sobel(gt, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gt, cv2.CV_32F, 0, 1, ksize=3)
    g = np.abs(gx) + np.abs(gy)
    h, w = gt.shape
    best = None
    for y in range(inside, h - win - inside, stride):
        for x in range(inside, w - win - inside, stride):
            s = float(g[y:y + win, x:x + win].mean())
            if best is None or s > best[0]:
                best = (s, y, x)
    return best


def stretched_range(gt_crop, pad=1.5):
    lo = float(gt_crop.min()) - pad
    hi = float(gt_crop.max()) + pad
    if hi - lo < 6:
        c = (lo + hi) / 2
        lo, hi = c - 3, c + 3
    return lo, hi


def grad_energy(img):
    gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)
    return float(np.mean(np.abs(gx) + np.abs(gy)))


def figure(path, gt, out_dn, out_cv, flat, edge, zoom=6):
    (_, fy, fx), (_, ey, ex) = flat, edge
    fw, ew = 48, 64
    lo, hi = stretched_range(gt[fy:fy + fw, fx:fx + fw])
    gray = dict(cmap="gray", interpolation="nearest")

    fig, axes = plt.subplots(3, 3, figsize=(12.0, 12.4))

    # ---- row 1: flat region, contrast stretched
    for i, (name, im) in enumerate([("GT", gt), ("DnCNN", out_dn), ("Converse-DnCNN", out_cv)]):
        c = im[fy:fy + fw, fx:fx + fw]
        axes[0, i].imshow(c, vmin=lo, vmax=hi, **gray)
        axes[0, i].set_title("{}   local std {:.2f}".format(name, c.std()), fontsize=12)
        axes[0, i].set_xticks([]); axes[0, i].set_yticks([])
    axes[0, 0].text(0.02, -0.12, "FLAT region, contrast stretched to {:g}-{:g}".format(lo, hi),
                    transform=axes[0, 0].transAxes, fontsize=9, color="#555555")

    # ---- row 2: edge region, 6x nearest
    for i, (name, im) in enumerate([("GT", gt), ("DnCNN", out_dn), ("Converse-DnCNN", out_cv)]):
        c = im[ey:ey + ew, ex:ex + ew]
        axes[1, i].imshow(c, vmin=0, vmax=255, **gray)
        axes[1, i].set_title("{}   edge energy {:.1f}".format(name, grad_energy(c)), fontsize=12)
        axes[1, i].set_xticks([]); axes[1, i].set_yticks([])
    axes[1, 0].text(0.02, -0.12, "EDGE region, {}x nearest (staircase / ringing check)".format(zoom),
                    transform=axes[1, 0].transAxes, fontsize=9, color="#555555")

    # ---- row 3: amplified error maps + signed error difference
    err_dn = np.abs(out_dn.astype(np.float32) - gt)
    err_cv = np.abs(out_cv.astype(np.float32) - gt)
    vmax = 8 * max(err_dn.max(), err_cv.max())
    for i, (name, e) in enumerate([("DnCNN", err_dn), ("Converse-DnCNN", err_cv)]):
        imh = axes[2, i].imshow(e * 8, cmap="inferno", vmin=0, vmax=vmax)
        axes[2, i].set_title("|{} - GT| x8   mean {:.2f}".format(name, e.mean()), fontsize=12)
        axes[2, i].set_xticks([]); axes[2, i].set_yticks([])
        plt.colorbar(imh, ax=axes[2, i], fraction=0.046, pad=0.02)
    diff = err_dn - err_cv  # >0 : DnCNN worse here
    lim = float(np.percentile(np.abs(diff), 99.5)) or 1.0
    imd = axes[2, 2].imshow(diff, cmap="coolwarm", vmin=-lim, vmax=lim)
    axes[2, 2].set_title("error difference  red = DnCNN worse", fontsize=12)
    axes[2, 2].set_xticks([]); axes[2, 2].set_yticks([])
    plt.colorbar(imd, ax=axes[2, 2], fraction=0.046, pad=0.02)

    fig.suptitle("Artifacts: DnCNN leaves low-frequency mottling, Converse-DnCNN over-smooths flat areas",
                 fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def figure_big(path, gt, out_dn, out_cv, flat, edge, zoom=10):
    """Slide-friendly: flat row and edge row as wide 1x3 strips."""
    fw = 48
    fy, fx = flat[1], flat[2]
    lo, hi = stretched_range(gt[fy:fy + fw, fx:fx + fw])
    ey, ex = edge[1], edge[2]
    fw3, fh3 = 12.6, 5.0
    gray = dict(interpolation="nearest")
    fig, axes = plt.subplots(1, 3, figsize=(fw3, fw3 * 0.36))
    for i, (name, im) in enumerate([("GT (clean)", gt), ("DnCNN", out_dn), ("Converse-DnCNN", out_cv)]):
        c = im[fy:fy + fw, fx:fx + fw]
        axes[i].imshow(c, vmin=lo, vmax=hi, cmap="gray", **gray)
        axes[i].set_title("{}\nlocal std {:.2f}".format(name, c.std()), fontsize=13)
        axes[i].axis("off")
    fig.suptitle(u"Flat patch, contrast-stretched to {:g}-{:g}".format(lo, hi), fontsize=13, y=1.02)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(fw3, fw3 * 0.36))
    for i, (name, im) in enumerate([("GT (clean)", gt), ("DnCNN", out_dn), ("Converse-DnCNN", out_cv)]):
        c = im[ey:ey + 64, ex:ex + 64]
        axes[i].imshow(c, vmin=0, vmax=255, cmap="gray", **gray)
        axes[i].set_title("{}\nedge energy {:.1f}".format(name, grad_energy(c)), fontsize=13)
        axes[i].axis("off")
    fig.suptitle(u"Edge patch, {}x nearest".format(zoom), fontsize=13, y=1.02)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path.replace(".png", "_edge.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def make_gif(path, gt, out_dn, out_cv, flat, zoom=6, ms=1000):
    from PIL import Image, ImageDraw
    _, fy, fx = flat
    fw = 48
    lo, hi = stretched_range(gt[fy:fy + fw, fx:fx + fw])
    frames = []
    for name, im in [("DnCNN", out_dn), ("Converse-DnCNN", out_cv)]:
        c = im[fy:fy + fw, fx:fx + fw].astype(np.float32)
        c = np.clip((c - lo) / (hi - lo), 0, 1) * 255
        big = cv2.resize(c.astype(np.uint8), (fw * zoom, fw * zoom), interpolation=cv2.INTER_NEAREST)
        pil = Image.fromarray(cv2.cvtColor(big, cv2.COLOR_GRAY2RGB))
        dr = ImageDraw.Draw(pil)
        dr.rectangle([0, 0, fw * zoom - 1, 30], fill=(0, 0, 0))
        dr.text((8, 8), "{}   local std {:.2f}   (contrast stretched)".format(
            name, im[fy:fy + fw, fx:fx + fw].std()), fill=(255, 230, 0))
        frames.append(pil)
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=ms, loop=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", nargs="+", default=["02"])
    ap.add_argument("--sigma", type=int, default=25)
    ap.add_argument("--zoom", type=int, default=6)
    ap.add_argument("--gif", action="store_true")
    args = ap.parse_args()

    os.makedirs(OUT, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dn = DnCNN().to(dev).eval()
    dn.load_state_dict(torch.load(os.path.join(ROOT, "repo", "DnCNN", "model_zoo", "dncnn_25.pth"),
                                  map_location="cpu"))
    cv_net = build_converse().to(dev).eval()
    cv_net.load_state_dict(torch.load(os.path.join(ROOT, "repo", "ConverseNet", "model_zoo", "converse_dncnn.pth"),
                                      map_location="cpu"))

    for name in args.images:
        if not os.path.splitext(name)[1]:
            name += ".png"
        stem = os.path.splitext(name)[0]
        folder = "BSD68" if stem.lower().startswith("test") else "Set12"
        gt = imread_gray(os.path.join(ROOT, "data", "denoise", folder, name))
        np.random.seed(0)
        noisy = gt.astype(np.float32) / 255.0 + np.random.normal(0, args.sigma / 255.0, gt.shape)
        out_dn, _ = run_model(dn, noisy, dev)
        out_cv, _ = run_model(cv_net, noisy, dev)

        flat = pick_flats(gt)
        edge = pick_edges(gt)
        p1 = os.path.join(OUT, "artifact_{}.png".format(stem))
        figure(p1, gt, out_dn, out_cv, flat, edge, args.zoom)
        p1b = os.path.join(OUT, "artifact_{}_big.png".format(stem))
        figure_big(p1b, gt, out_dn, out_cv, flat, edge, args.zoom)

        fs, fy, fx = flat
        es, ey, ex = edge
        print("{}  PSNR DnCNN {:.2f} / Converse {:.2f}".format(
            name, calculate_psnr(out_dn, gt), calculate_psnr(out_cv, gt)))
        print("   flat  window (y{},x{}) GT std {:.2f} | DnCNN {:.2f} | Converse {:.2f}".format(
            fy, fx, fs, out_dn[fy:fy + 48, fx:fx + 48].std(), out_cv[fy:fy + 48, fx:fx + 48].std()))
        print("   edge  window (y{},x{}) GT energy {:.1f} | DnCNN {:.1f} | Converse {:.1f}".format(
            ey, ex, grad_energy(gt[ey:ey + 64, ex:ex + 64]),
            grad_energy(out_dn[ey:ey + 64, ex:ex + 64]), grad_energy(out_cv[ey:ey + 64, ex:ex + 64])))
        print("   -> {}".format(p1))
        if args.gif:
            p2 = os.path.join(OUT, "artifact_{}_flip.gif".format(stem))
            make_gif(p2, gt, out_dn, out_cv, flat, args.zoom)
            print("   -> {}".format(p2))


if __name__ == "__main__":
    main()

