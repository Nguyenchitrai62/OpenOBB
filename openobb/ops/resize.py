"""cv2.INTER_AREA downscaling on the GPU (F119).

Why: a drawing page (e.g. 2338 x 3307) is shrunk to long side 1280 with cv2.INTER_AREA before the network, as in
training (data/dota.py). On the CPU that resize plus the BGR flip / padding copies took ~28 ms per page on an i5-14400
and ~100 ms on a 2-vCPU cloud VM (Kaggle T4): a large part of why OpenOBB looked 2x slower than YOLO on machines with
weaker CPUs, while its T4 network was only 1.2x YOLO26x's (F119).

INTER_AREA downscaling is a separable box filter: output pixel i averages the input over [i*s, (i+1)*s), s = in/out,
with the fractional pixels at both ends weighted by their overlap. The per-axis weights are OpenCV's own table
(computeResizeAreaTab: same 1e-3 cut-offs, float32 weights, horizontal pass then vertical, float32 sums), so each
output pixel is a few gathers and multiply-adds in float32: ~1 ms on a T4 instead of a full-image prefix sum in
int64 / float64 (fp64 runs at 1/32 rate on consumer GPUs). Same values as OpenCV up to float rounding
(|diff| <= 1 on a few pixels, tests/test_resize.py).
"""
import math
from functools import lru_cache

import numpy as np
import torch


@lru_cache(maxsize=64)
def _area_taps(n_in, n_out):
    """OpenCV's INTER_AREA table for one axis -> (idx (n_out, T) int64, w (n_out, T) float32); unused taps weigh 0."""
    s = n_in / n_out
    rows = []
    for d in range(n_out):
        f1 = d * s
        f2 = f1 + s
        cw = min(s, n_in - f1)
        s1, s2 = math.ceil(f1), math.floor(f2)
        s2 = min(s2, n_in - 1)
        s1 = min(s1, s2)
        taps = []
        if s1 - f1 > 1e-3:
            taps.append((s1 - 1, (s1 - f1) / cw))
        taps += [(j, 1.0 / cw) for j in range(s1, s2)]
        if f2 - s2 > 1e-3:
            taps.append((s2, min(min(f2 - s2, 1.0), cw) / cw))
        rows.append(taps)
    T = max(len(t) for t in rows)
    idx = np.zeros((n_out, T), np.int64)
    w = np.zeros((n_out, T), np.float32)
    for d, taps in enumerate(rows):
        for t, (j, v) in enumerate(taps):
            idx[d, t], w[d, t] = j, v
        idx[d, len(taps):] = taps[-1][0]
    return idx, w


@lru_cache(maxsize=64)
def _tables(n_in, n_out, device):
    idx, w = _area_taps(int(n_in), int(n_out))
    return torch.from_numpy(idx).to(device), torch.from_numpy(w).to(device)


def resize_area(img, out_h, out_w):
    """uint8 (H, W, C) tensor -> uint8 (out_h, out_w, C), as cv2.resize(..., interpolation=cv2.INTER_AREA) for a
    downscale (out_h <= H, out_w <= W). Runs on the tensor's device."""
    H, W = img.shape[:2]
    if out_h > H or out_w > W:
        raise ValueError("resize_area: downscaling only (cv2.INTER_AREA upscales bilinearly)")
    if H % out_h == 0 and W % out_w == 0:
        # OpenCV's integer-factor path: exact integer box sums, halves rounded up
        kh, kw = H // out_h, W // out_w
        x = img.permute(2, 0, 1).unsqueeze(0).float()
        x = torch.nn.functional.avg_pool2d(x, (kh, kw)) if kh * kw > 1 else x
        return (x * 1.0).add_(0.5).floor_().clamp_(0, 255).to(torch.uint8)[0].permute(1, 2, 0).contiguous()
    x = img
    if out_w != W:                                         # horizontal: (H, W, C) -> (H, out_w, C)
        idx, w = _tables(W, out_w, img.device)
        x = (x[:, idx].float() * w[None, :, :, None]).sum(2)
    else:
        x = x.float()
    if out_h != H:                                         # vertical: (H, out_w, C) -> (out_h, out_w, C)
        idx, w = _tables(H, out_h, img.device)
        x = (x[idx] * w[:, :, None, None]).sum(1)
    return x.round_().clamp_(0, 255).to(torch.uint8)
