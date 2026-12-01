"""openobb.ops.resize.resize_area: the GPU INTER_AREA downscale gives OpenCV's pixels (F119)."""
import cv2
import numpy as np
import pytest
import torch

from openobb.ops.resize import resize_area


@pytest.mark.parametrize("shape", [(100, 150, 37, 61), (64, 64, 32, 32), (99, 77, 33, 11), (999, 777, 500, 388),
                                   (10, 10, 10, 3), (2338, 3307, 905, 1280), (40, 60, 40, 60)])
def test_matches_cv2_inter_area(shape):
    H, W, oh, ow = shape
    im = np.random.default_rng(H * W).integers(0, 256, (H, W, 3), dtype=np.uint8)
    a = cv2.resize(im, (ow, oh), interpolation=cv2.INTER_AREA).astype(int)
    b = resize_area(torch.from_numpy(im), oh, ow).numpy().astype(int)
    d = np.abs(a - b)
    assert b.shape == a.shape
    # OpenCV accumulates in float32: a value within ~1e-6 of x.5 can round the other way
    assert d.max() <= 1 and (d > 0).sum() <= max(5, 1e-3 * d.size)


def test_smooth_page_like_image_is_exact_enough():
    y, x = np.mgrid[0:700, 0:990]
    im = np.stack([(x * 7 + y * 3) % 256, (x // 3) % 256, np.where((x // 40 + y // 40) % 2, 255, 0)], -1).astype(np.uint8)
    a = cv2.resize(im, (640, 452), interpolation=cv2.INTER_AREA).astype(int)
    b = resize_area(torch.from_numpy(im), 452, 640).numpy().astype(int)
    assert np.abs(a - b).max() <= 1


def test_upscale_rejected():
    with pytest.raises(ValueError):
        resize_area(torch.zeros(10, 10, 3, dtype=torch.uint8), 20, 10)


class _Capture(torch.nn.Module):
    """Stand-in network: records its input, returns no detections."""
    def forward(self, x, ctx=None):
        self.x = x.clone()
        B = x.shape[0]
        return {"pred_logits": torch.full((B, 4, 2), -30.0), "pred_boxes": torch.zeros(B, 4, 5)}


@pytest.mark.parametrize("hw", [(1654, 2338), (700, 1280), (300, 500)])
def test_gpu_preprocess_gives_the_cpu_network_input(monkeypatch, hw):
    from openobb.predict import predict_image
    img = np.random.default_rng(1).integers(0, 256, (*hw, 3), dtype=np.uint8)
    img[: hw[0] // 2] = 255                                          # a page: mostly white, some ink
    size = 1280
    scale = size / max(hw) if max(hw) > size else 1.0
    outs = {}
    for mode in ("0", "force"):
        monkeypatch.setenv("OPENOBB_GPU_PREPROCESS", mode)
        monkeypatch.setenv("OPENOBB_AUTOTUNE", "0")
        net = _Capture()
        info = {}
        predict_image(net, img, size, 200, 8, torch.device("cpu"), 10, scale=scale, info=info)
        outs[mode] = (net.x, info["shape"])
    (a, sa), (b, sb) = outs["0"], outs["force"]
    assert sa == sb and a.shape == b.shape
    d = (a - b).abs() * 255
    assert d.max() <= 1.001 and (d > 0.5).float().mean() < 1e-3
