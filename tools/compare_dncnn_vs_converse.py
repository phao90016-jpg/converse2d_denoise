# -*- coding: utf-8 -*-
"""
Fair side-by-side comparison: classic DnCNN vs Converse-DnCNN on Set12 / BSD68.

Design notes
------------
* Same noisy input for both models: np.random.seed(0) + np.random.normal(0, sigma/255, ...)
  This is exactly what both official test scripts do, so numbers stay comparable
  with the paper / repo logs.
* Same metrics: utils.utils_image.calculate_psnr / calculate_ssim imported from
  the ConverseNet repo (identical code path as its own test script).
* DnCNN: KAIR's dncnn_25.pth = 17 conv layers, BN merged, act_mode='R',
  residual learning (out = x - net(x)). No BN modules in the state_dict.
* Unicode-safe I/O: np.fromfile + cv2.imdecode (cv2.imread fails on non-ASCII
  paths on Windows).

Usage
-----
conda run -n converse2d python tools/compare_dncnn_vs_converse.py --set set12 --sigma 25
"""

import argparse
import csv
import json
import os
import sys
import time

import numpy as np
import cv2
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_CONVERSE = os.path.join(ROOT, "repo", "ConverseNet")
REPO_DNCNN = os.path.join(ROOT, "repo", "DnCNN")

sys.path.insert(0, REPO_CONVERSE)

from utils.utils_image import calculate_psnr, calculate_ssim  # noqa: E402


# --------------------------------------------------------------------------
# I/O
# --------------------------------------------------------------------------
def imread_gray(path):
    buf = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise RuntimeError("failed to decode: {}".format(path))
    return img  # HxW uint8


def imwrite_unicode(path, img):
    ext = os.path.splitext(path)[1]
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        raise RuntimeError("encode failed: {}".format(path))
    buf.tofile(path)


# --------------------------------------------------------------------------
# DnCNN (17 conv, BN merged, residual learning) - mirrors KAIR model_zoo/dncnn_25.pth
# --------------------------------------------------------------------------
class DnCNN(nn.Module):
    def __init__(self, in_nc=1, out_nc=1, nc=64, nb=17):
        super().__init__()
        layers = [nn.Conv2d(in_nc, nc, 3, 1, 1, bias=True), nn.ReLU(inplace=True)]
        for _ in range(nb - 2):
            layers += [nn.Conv2d(nc, nc, 3, 1, 1, bias=True), nn.ReLU(inplace=True)]
        layers += [nn.Conv2d(nc, out_nc, 3, 1, 1, bias=True)]
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return x - self.model(x)  # residual learning


def build_converse():
    from models.converse_dncnn import ConverseDnCNN
    return ConverseDnCNN(in_channels=1, kernel_size=7, num_features=64,
                         padding=6, padding_mode="circular")


@torch.no_grad()
def run_model(model, img_float01, device, strength=1.0):
    # feed the *unquantized* noisy image, exactly like the official scripts do
    x = torch.from_numpy(np.ascontiguousarray(img_float01, dtype=np.float32))[None, None].to(device)
    t0 = time.perf_counter()
    y = model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) * 1000.0
    if strength != 1.0:
        # Scale the learned correction around the noisy input. This is an
        # optional ablation parameter for visual demonstrations. With the
        # default value 1.0, the original model output is preserved exactly.
        y = x + strength * (y - x)
    y = torch.clamp(y, 0.0, 1.0)[0, 0].float().cpu().numpy()
    return (y * 255.0).round().astype(np.uint8), dt


def experiment_suffix(dncnn_strength, converse_strength):
    """Create a stable filename suffix for non-default output strengths."""
    if dncnn_strength == 1.0 and converse_strength == 1.0:
        return ""
    dn = "{:.2f}".format(dncnn_strength).replace(".", "p")
    cv = "{:.2f}".format(converse_strength).replace(".", "p")
    return "_dncnn{}_converse{}".format(dn, cv)


# --------------------------------------------------------------------------
# figure
# --------------------------------------------------------------------------
def save_triptych(path, img_list, titles, crop=(64, 160), zoom=3):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(img_list)
    fig, axes = plt.subplots(2, n, figsize=(3.4 * n, 7.0))
    cy0, cy1 = crop
    for i, (img, title) in enumerate(zip(img_list, titles)):
        axes[0, i].imshow(img, cmap="gray", vmin=0, vmax=255)
        axes[0, i].set_title(title, fontsize=10)
        axes[0, i].axis("off")
        axes[1, i].imshow(img[cy0:cy1, cy0:cy1], cmap="gray", vmin=0, vmax=255,
                          interpolation="nearest", extent=(0, cy1 - cy0, cy1 - cy0, 0))
        axes[1, i].axis("off")
    axes[1, 0].text(0.02, 0.98, "zoom x{}".format(zoom), color="yellow", fontsize=9,
                    va="top", transform=axes[1, 0].transAxes)
    fig.suptitle("Gaussian denoising, sigma = 25 (same noise seed for all)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="set12", help="set12 or bsd68")
    ap.add_argument("--sigma", type=int, default=25)
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "denoise"))
    ap.add_argument("--out", default=os.path.join(ROOT, "outputs", "compare"))
    ap.add_argument("--dncnn-weight", default=os.path.join(REPO_DNCNN, "model_zoo", "dncnn_25.pth"))
    ap.add_argument("--converse-weight", default=os.path.join(REPO_CONVERSE, "model_zoo", "converse_dncnn.pth"))
    ap.add_argument("--figures", type=int, default=2, help="how many triptych figures to render")
    ap.add_argument("--fig-crop", type=int, nargs=2, default=[64, 160])
    ap.add_argument("--dncnn-strength", type=float, default=1.0,
                    help="scale DnCNN's learned correction around the noisy input")
    ap.add_argument("--converse-strength", type=float, default=1.0,
                    help="scale Converse-DnCNN's learned correction around the noisy input")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    folder = os.path.join(args.data, "Set12" if args.set.lower() == "set12" else "BSD68")
    files = sorted(f for f in os.listdir(folder) if os.path.splitext(f)[1].lower() in
                   (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"))
    if not files:
        sys.exit("no images in {}".format(folder))

    dncnn = DnCNN().to(device).eval()
    dncnn.load_state_dict(torch.load(args.dncnn_weight, map_location="cpu"), strict=True)

    converse = build_converse().to(device).eval()
    converse.load_state_dict(torch.load(args.converse_weight, map_location="cpu"), strict=True)

    n_dn = sum(p.numel() for p in dncnn.parameters())
    n_cv = sum(p.numel() for p in converse.parameters())

    rows = []
    t_dn_all = t_cv_all = 0.0
    for idx, fname in enumerate(files):
        path = os.path.join(folder, fname)
        img_H = imread_gray(path)
        np.random.seed(0)  # identical noise to both official scripts
        img_noisy_f = img_H.astype(np.float32) / 255.0 + np.random.normal(0, args.sigma / 255.0, img_H.shape)
        img_noisy_u8 = np.clip(img_noisy_f * 255.0, 0, 255).round().astype(np.uint8)

        out_dn, dt_dn = run_model(dncnn, img_noisy_f, device, args.dncnn_strength)
        out_cv, dt_cv = run_model(converse, img_noisy_f, device, args.converse_strength)
        t_dn_all += dt_dn
        t_cv_all += dt_cv

        rows.append({
            "image": fname,
            "psnr_noisy": calculate_psnr(img_noisy_u8, img_H),
            "psnr_dncnn": calculate_psnr(out_dn, img_H),
            "ssim_dncnn": calculate_ssim(out_dn, img_H),
            "psnr_converse": calculate_psnr(out_cv, img_H),
            "ssim_converse": calculate_ssim(out_cv, img_H),
            "ms_dncnn": dt_dn,
            "ms_converse": dt_cv,
        })
        print("[{:>2}/{}] {:<12} noisy {:6.2f} | DnCNN {:6.2f}/{:0.4f} | Converse {:6.2f}/{:0.4f}".format(
            idx + 1, len(files), fname, rows[-1]["psnr_noisy"], rows[-1]["psnr_dncnn"],
            rows[-1]["ssim_dncnn"], rows[-1]["psnr_converse"], rows[-1]["ssim_converse"]))

        if idx < args.figures:
            base = os.path.splitext(fname)[0]
            strength_suffix = experiment_suffix(args.dncnn_strength, args.converse_strength)
            fig_path = os.path.join(
                args.out, "{}_sigma{}{}_triptych.png".format(base, args.sigma, strength_suffix)
            )
            dn_title = "DnCNN  {:.2f} dB".format(rows[-1]["psnr_dncnn"])
            cv_title = "Converse-DnCNN  {:.2f} dB".format(rows[-1]["psnr_converse"])
            if args.dncnn_strength != 1.0:
                dn_title += "  (s={:.2f})".format(args.dncnn_strength)
            if args.converse_strength != 1.0:
                cv_title += "  (s={:.2f})".format(args.converse_strength)
            save_triptych(
                fig_path,
                [img_noisy_u8, out_dn, out_cv],
                ["Noisy  {:.2f} dB".format(rows[-1]["psnr_noisy"]),
                 dn_title,
                 cv_title],
                crop=tuple(args.fig_crop),
            )
            print("      figure -> {}".format(fig_path))

    avg = lambda k: float(np.mean([r[k] for r in rows]))
    summary = {
        "dataset": args.set,
        "sigma": args.sigma,
        "images": len(rows),
        "params_dncnn": n_dn,
        "params_converse": n_cv,
        "avg_psnr_noisy": round(avg("psnr_noisy"), 4),
        "avg_psnr_dncnn": round(avg("psnr_dncnn"), 4),
        "avg_psnr_converse": round(avg("psnr_converse"), 4),
        "avg_ssim_dncnn": round(avg("ssim_dncnn"), 4),
        "avg_ssim_converse": round(avg("ssim_converse"), 4),
        "avg_ms_dncnn": round(t_dn_all / len(rows), 2),
        "avg_ms_converse": round(t_cv_all / len(rows), 2),
        "device": str(device),
        "dncnn_strength": args.dncnn_strength,
        "converse_strength": args.converse_strength,
    }

    strength_suffix = experiment_suffix(args.dncnn_strength, args.converse_strength)
    csv_path = os.path.join(args.out, "{}_sigma{}{}_metrics.csv".format(
        args.set, args.sigma, strength_suffix
    ))
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    json_path = os.path.join(args.out, "{}_sigma{}{}_summary.json".format(
        args.set, args.sigma, strength_suffix
    ))
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)

    print("\n=== avg over {} images (sigma={}) ===".format(len(rows), args.sigma))
    for k in ("avg_psnr_noisy", "avg_psnr_dncnn", "avg_psnr_converse", "avg_ssim_dncnn", "avg_ssim_converse"):
        print("  {:<20} {:.4f}".format(k, summary[k]))
    print("  {:.<20} {} / {} ms".format("params dncnn/converse", n_dn, n_cv))
    print("  {:.<20} {:.1f} / {:.1f} ms/img".format("infer time", summary["avg_ms_dncnn"], summary["avg_ms_converse"]))
    print("  {:.<20} {:.2f} / {:.2f}".format(
        "correction strength", args.dncnn_strength, args.converse_strength
    ))
    print("\nCSV     -> {}".format(csv_path))
    print("SUMMARY -> {}".format(json_path))


if __name__ == "__main__":
    main()
