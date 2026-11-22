# -*- coding: utf-8 -*-
"""Warm-start inference benchmark: DnCNN vs Converse-DnCNN at 256 and 512 resolution."""
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "repo", "ConverseNet"))
sys.path.insert(0, os.path.join(ROOT, "tools"))

from compare_dncnn_vs_converse import DnCNN, build_converse  # noqa: E402

N_WARM, N_RUN = 3, 10
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def bench(model, name, size):
    x = torch.rand(1, 1, size, size, device=dev)
    model.eval()
    with torch.no_grad():
        for _ in range(N_WARM):
            model(x)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        ts = []
        for _ in range(N_RUN):
            t0 = time.perf_counter()
            model(x)
            torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1000)
    ts = np.array(ts)
    peak = torch.cuda.max_memory_allocated() / 1024 ** 2
    print("{:<16} {:>3}x{:<3} median {:8.1f} ms | min {:8.1f} ms | peak alloc {:7.0f} MiB".format(
        name, size, size, np.median(ts), ts.min(), peak))
    return float(np.median(ts))


dn = DnCNN().to(dev)
dn.load_state_dict(torch.load(os.path.join(ROOT, "repo", "DnCNN", "model_zoo", "dncnn_25.pth"),
                              map_location="cpu"))
cv = build_converse().to(dev)
cv.load_state_dict(torch.load(os.path.join(ROOT, "repo", "ConverseNet", "model_zoo", "converse_dncnn.pth"),
                              map_location="cpu"))

print("device:", torch.cuda.get_device_name(0), "| batch 1 | median of {} runs after {} warmups".format(N_RUN, N_WARM))
print("params: DnCNN {} | Converse-DnCNN {}".format(
    sum(p.numel() for p in dn.parameters()), sum(p.numel() for p in cv.parameters())))
for size in (256, 512):
    t_dn = bench(dn, "DnCNN", size)
    t_cv = bench(cv, "Converse-DnCNN", size)
    print("      -> slowdown x{:.1f} at {}x{}".format(t_cv / t_dn, size, size))
