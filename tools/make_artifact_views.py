# -*- coding: utf-8 -*-
"""
Artifact-focused visual comparison: the traditional DnCNN baseline vs
Converse-DnCNN.

Why the plain side-by-side is useless here: the two outputs differ by 0.2-0.5 dB,
which is invisible at 1:1. Two encodings that DO expose it:

1. FLAT REGION, CONTRAST-STRETCHED
   A near-constant patch (sky/wall). Display range is squeezed to the patch's own
   grey span (a few levels), so each 1-grey step becomes a visible plateau.
   -> DnCNN keeps low-frequency mottling, Converse over-smooths ("waxy" look).
2. EDGE REGION, 6x NEAREST ZOOM
   -> shows edge crispness / ringing.

Plus amplified |out-GT| maps (x8) for magnitude, a signed error difference map,
and a difference-first figure. The difference-first figure marks the direct
output difference and automatically selects the crop where the two models
disagree most. An animated flip for the flat patch is also available.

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
from matplotlib.patches import Rectangle  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "repo", "ConverseNet"))
sys.path.insert(0, os.path.join(ROOT, "tools"))

from compare_dncnn_vs_converse import (  # noqa: E402
    DnCNN,
    build_converse,
    experiment_suffix,
    imread_gray,
    run_model,
)
from utils.utils_image import calculate_psnr, calculate_ssim  # noqa: E402

OUT = os.path.join(ROOT, "outputs", "artifacts")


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


def pick_difference(out_dn, out_cv, win=64, inside=8):
    """Find the square with the largest mean absolute output difference."""
    diff = np.abs(out_dn.astype(np.float32) - out_cv.astype(np.float32))
    height, width = diff.shape
    win = min(win, height, width)
    inside = min(inside, (min(height, width) - win) // 2)
    integral = cv2.integral(diff[inside:height - inside, inside:width - inside],
                            sdepth=cv2.CV_64F)
    sums = integral[win:, win:] - integral[:-win, win:] - integral[win:, :-win] + integral[:-win, :-win]
    y, x = np.unravel_index(sums.argmax(), sums.shape)
    return float(sums[y, x] / win**2), y + inside, x + inside, win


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


def figure(path, gt, out_dn, out_cv, flat, edge, zoom=6,
           dn_label="Traditional DnCNN", cv_label="Converse-DnCNN"):
    (_, fy, fx), (_, ey, ex) = flat, edge
    fw, ew = 48, 64
    lo, hi = stretched_range(gt[fy:fy + fw, fx:fx + fw])
    gray = dict(cmap="gray", interpolation="nearest")

    fig, axes = plt.subplots(3, 3, figsize=(12.0, 12.4))

    # ---- row 1: flat region, contrast stretched
    for i, (name, im) in enumerate([("GT", gt), (dn_label, out_dn), (cv_label, out_cv)]):
        c = im[fy:fy + fw, fx:fx + fw]
        axes[0, i].imshow(c, vmin=lo, vmax=hi, **gray)
        axes[0, i].set_title("{}   local std {:.2f}".format(name, c.std()), fontsize=12)
        axes[0, i].set_xticks([]); axes[0, i].set_yticks([])
    axes[0, 0].text(0.02, -0.12, "FLAT region, contrast stretched to {:g}-{:g}".format(lo, hi),
                    transform=axes[0, 0].transAxes, fontsize=9, color="#555555")

    # ---- row 2: edge region, 6x nearest
    for i, (name, im) in enumerate([("GT", gt), (dn_label, out_dn), (cv_label, out_cv)]):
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
    for i, (name, e) in enumerate([(dn_label, err_dn), (cv_label, err_cv)]):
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

    fig.suptitle("Artifacts: {} vs {}".format(dn_label, cv_label),
                 fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def figure_difference(path, gt, noisy, out_dn, out_cv, difference, title, gain=4.0,
                      dn_label="DnCNN (baseline)", cv_label="Converse-DnCNN"):
    score, y, x, win = difference
    crop = (slice(y, y + win), slice(x, x + win))
    clean = gt.astype(np.float32)
    signed = out_cv.astype(np.float32) - out_dn
    dn_error = np.abs(out_dn - clean)
    cv_error = np.abs(out_cv - clean)
    error_gap = dn_error - cv_error

    # Apply display gain through the color limits, so the scale stays in gray levels.
    diff_limit = max(8.0, 2.0 * np.percentile(np.abs(signed), 99)) / gain
    gap_limit = max(1.0, np.percentile(np.abs(error_gap), 99))
    crop_lo, crop_hi = stretched_range(gt[crop])

    fig, axes = plt.subplots(3, 4, figsize=(14, 11), layout="constrained")
    gray = dict(cmap="gray", interpolation="nearest")
    marker_color = "#F2BA38"
    panels = [
        (gt, "Clean reference", "", ""),
        (noisy, "Noisy input", f"PSNR {calculate_psnr(noisy, gt):.2f} dB",
         f"MAE {np.abs(noisy[crop] - clean[crop]).mean():.2f}"),
        (out_dn, dn_label,
         f"{calculate_psnr(out_dn, gt):.2f} dB  /  SSIM {calculate_ssim(out_dn, gt):.4f}",
         f"MAE {dn_error[crop].mean():.2f}"),
        (out_cv, cv_label,
         f"{calculate_psnr(out_cv, gt):.2f} dB  /  SSIM {calculate_ssim(out_cv, gt):.4f}",
         f"MAE {cv_error[crop].mean():.2f}"),
    ]

    for col, (img, label, metrics, local_mae) in enumerate(panels):
        ax = axes[0, col]
        ax.imshow(img, vmin=0, vmax=255, **gray)
        ax.add_patch(Rectangle((x - 0.5, y - 0.5), win, win,
                               fill=False, edgecolor=marker_color, linewidth=1.8))
        ax.set_title(f"{label}\n{metrics}", fontsize=11)
        ax = axes[1, col]
        ax.imshow(img[crop], vmin=crop_lo, vmax=crop_hi, **gray)
        ax.set_title(
            f"Crop {win} × {win} px  |  gray {crop_lo:g} to {crop_hi:g}" if col == 0
            else f"Crop  |  {local_mae} gray levels",
            fontsize=10,
        )

    maps = [
        (signed, diff_limit, "Output difference", "Converse − DnCNN"),
        (error_gap, gap_limit, "Absolute error difference", "Red: larger DnCNN error  |  Blue: larger Converse error"),
    ]
    for group, (values, limit, label, legend) in enumerate(maps):
        left, right = axes[2, 2 * group:2 * group + 2]
        scale = dict(cmap="RdBu_r", vmin=-limit, vmax=limit, interpolation="nearest")
        color = left.imshow(values, **scale)
        left.add_patch(Rectangle((x - 0.5, y - 0.5), win, win,
                                 fill=False, edgecolor=marker_color, linewidth=1.8))
        right.imshow(values[crop], **scale)
        left.set_title(f"{label}\nFull image", fontsize=11)
        right.set_title(f"{label}\nCrop", fontsize=11)
        bar = fig.colorbar(color, ax=[left, right], orientation="horizontal",
                           fraction=0.08, pad=0.04, shrink=0.88, aspect=32, extend="both")
        bar.set_label(f"{legend}\nGray levels", fontsize=10)

    for ax in axes.flat:
        ax.set_axis_off()

    fig.suptitle(
        f"{title}\n"
        f"Highlighted crop  |  mean absolute output difference {score:.2f} gray levels"
        f"  |  output difference display gain ×{gain:g}",
        fontsize=13,
    )
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def figure_big(path, gt, out_dn, out_cv, flat, edge, zoom=10,
               dn_label="Traditional DnCNN", cv_label="Converse-DnCNN"):
    """Slide-friendly: flat row and edge row as wide 1x3 strips."""
    fw = 48
    fy, fx = flat[1], flat[2]
    lo, hi = stretched_range(gt[fy:fy + fw, fx:fx + fw])
    ey, ex = edge[1], edge[2]
    fw3, fh3 = 12.6, 5.0
    gray = dict(interpolation="nearest")
    fig, axes = plt.subplots(1, 3, figsize=(fw3, fw3 * 0.36))
    for i, (name, im) in enumerate([("GT (clean)", gt), (dn_label, out_dn), (cv_label, out_cv)]):
        c = im[fy:fy + fw, fx:fx + fw]
        axes[i].imshow(c, vmin=lo, vmax=hi, cmap="gray", **gray)
        axes[i].set_title("{}\nlocal std {:.2f}".format(name, c.std()), fontsize=13)
        axes[i].axis("off")
    fig.suptitle(u"Flat patch, contrast-stretched to {:g}-{:g}".format(lo, hi), fontsize=13, y=1.02)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(fw3, fw3 * 0.36))
    for i, (name, im) in enumerate([("GT (clean)", gt), (dn_label, out_dn), (cv_label, out_cv)]):
        c = im[ey:ey + 64, ex:ex + 64]
        axes[i].imshow(c, vmin=0, vmax=255, cmap="gray", **gray)
        axes[i].set_title("{}\nedge energy {:.1f}".format(name, grad_energy(c)), fontsize=13)
        axes[i].axis("off")
    fig.suptitle(u"Edge patch, {}x nearest".format(zoom), fontsize=13, y=1.02)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path.replace(".png", "_edge.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def make_gif(path, gt, out_dn, out_cv, flat, zoom=6, ms=1000,
             dn_label="Traditional DnCNN", cv_label="Converse-DnCNN"):
    from PIL import Image, ImageDraw
    _, fy, fx = flat
    fw = 48
    lo, hi = stretched_range(gt[fy:fy + fw, fx:fx + fw])
    frames = []
    for name, im in [(dn_label, out_dn), (cv_label, out_cv)]:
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
    ap.add_argument("--diff-window", type=int, default=64,
                    help="crop size for the automatically selected disagreement view")
    ap.add_argument("--diff-gain", type=float, default=4.0,
                    help="display gain for the direct model difference")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--no-difference-view", action="store_true",
                      help="skip the output and error difference figure")
    mode.add_argument("--difference-only", action="store_true",
                      help="skip the flat and edge comparison PNGs")
    ap.add_argument("--dncnn-strength", type=float, default=1.0,
                    help="scale DnCNN's learned correction around the noisy input")
    ap.add_argument("--converse-strength", type=float, default=1.0,
                    help="scale Converse-DnCNN's learned correction around the noisy input")
    args = ap.parse_args()
    if args.diff_window < 1:
        ap.error("--diff-window must be positive")
    if not np.isfinite(args.diff_gain) or args.diff_gain <= 0:
        ap.error("--diff-gain must be positive and finite")

    os.makedirs(OUT, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dn = DnCNN().to(dev).eval()
    dn.load_state_dict(torch.load(os.path.join(ROOT, "repo", "DnCNN", "model_zoo", "dncnn_25.pth"),
                                  map_location="cpu"))
    cv_net = build_converse().to(dev).eval()
    cv_net.load_state_dict(torch.load(os.path.join(ROOT, "repo", "ConverseNet", "model_zoo", "converse_dncnn.pth"),
                                      map_location="cpu"))

    dn_label = "DnCNN (baseline)"
    cv_label = "Converse-DnCNN"
    if args.dncnn_strength != 1.0:
        dn_label += " (s={:.2f})".format(args.dncnn_strength)
    if args.converse_strength != 1.0:
        cv_label += " (s={:.2f})".format(args.converse_strength)
    strength_suffix = experiment_suffix(args.dncnn_strength, args.converse_strength)
    sigma_suffix = "" if args.sigma == 25 else "_sigma{}".format(args.sigma)
    artifact_suffix = sigma_suffix + strength_suffix

    for name in args.images:
        if not os.path.splitext(name)[1]:
            name += ".png"
        stem = os.path.splitext(name)[0]
        folder = "BSD68" if stem.lower().startswith("test") else "Set12"
        gt = imread_gray(os.path.join(ROOT, "data", "denoise", folder, name))
        np.random.seed(0)
        noisy = gt.astype(np.float32) / 255.0 + np.random.normal(0, args.sigma / 255.0, gt.shape)
        out_dn, _ = run_model(dn, noisy, dev, args.dncnn_strength)
        out_cv, _ = run_model(cv_net, noisy, dev, args.converse_strength)

        print("{}  PSNR DnCNN {:.2f} / Converse {:.2f}".format(
            name, calculate_psnr(out_dn, gt), calculate_psnr(out_cv, gt)))
        if not args.no_difference_view:
            noisy_u8 = (noisy * 255.0).clip(0, 255).round().astype(np.uint8)
            difference = pick_difference(out_dn, out_cv, win=args.diff_window)
            score, y, x, win = difference
            p_diff = os.path.join(OUT, "artifact_{}_difference{}.png".format(stem, artifact_suffix))
            title = f"{folder} / {name}  |  Gaussian denoising  |  σ = {args.sigma}"
            figure_difference(p_diff, gt, noisy_u8, out_dn, out_cv, difference,
                              title, gain=args.diff_gain,
                              dn_label=dn_label, cv_label=cv_label)
            print(f"   {win}x{win} crop (y={y}, x={x}), mean |Converse-DnCNN| {score:.2f}")
            print("   -> {}".format(p_diff))

        if not args.difference_only or args.gif:
            flat = pick_flats(gt)
        if not args.difference_only:
            edge = pick_edges(gt)
            p1 = os.path.join(OUT, "artifact_{}{}.png".format(stem, artifact_suffix))
            figure(p1, gt, out_dn, out_cv, flat, edge, args.zoom, dn_label, cv_label)
            p1b = os.path.join(OUT, "artifact_{}_big{}.png".format(stem, artifact_suffix))
            figure_big(p1b, gt, out_dn, out_cv, flat, edge, args.zoom, dn_label, cv_label)

            fs, fy, fx = flat
            _, ey, ex = edge
            print("   flat  window (y{},x{}) GT std {:.2f} | DnCNN {:.2f} | Converse {:.2f}".format(
                fy, fx, fs, out_dn[fy:fy + 48, fx:fx + 48].std(), out_cv[fy:fy + 48, fx:fx + 48].std()))
            print("   edge  window (y{},x{}) GT energy {:.1f} | DnCNN {:.1f} | Converse {:.1f}".format(
                ey, ex, grad_energy(gt[ey:ey + 64, ex:ex + 64]),
                grad_energy(out_dn[ey:ey + 64, ex:ex + 64]), grad_energy(out_cv[ey:ey + 64, ex:ex + 64])))
            print("   -> {}".format(p1))
        if args.gif:
            p2 = os.path.join(OUT, "artifact_{}_flip{}.gif".format(stem, artifact_suffix))
            make_gif(p2, gt, out_dn, out_cv, flat, args.zoom,
                     dn_label=dn_label, cv_label=cv_label)
            print("   -> {}".format(p2))


if __name__ == "__main__":
    main()

