"""Equivalence & correctness tests for the training and inference speed optimizations (zero accuracy loss)."""
import math

import cv2
import numpy as np
import pytest
import torch

torch.set_num_threads(1)


def test_scale_guard_fp16_matches_fp32():
    from openobb.models.openobb7 import ScaleGuard
    sg = ScaleGuard(tau=4.0)
    g = torch.Generator().manual_seed(0)
    for scale in (0.5, 10.0, 500.0):
        x32 = torch.randn(2, 16, 12, 12, generator=g) * scale
        x16 = x32.half()
        y32 = sg(x16.float()).half()
        y16 = sg(x16)
        assert y16.dtype == torch.float16
        assert torch.allclose(y16.float(), y32.float(), rtol=2e-2, atol=2e-2), scale


def test_batched_decode_matches_reference():
    from openobb.models.openobb3 import ALONG_BINS, REG_CH, THICK_BINS, _expect, decode
    g = torch.Generator().manual_seed(0)
    B, A, G = 2, 50, 3
    reg = torch.randn(B, A, G, REG_CH, generator=g)
    pts = torch.rand(A, 2, generator=g) * 512
    st = torch.tensor([8.0] * 30 + [16.0] * 15 + [32.0] * 5)
    got = decode(reg, pts, st)
    # Reference per-group decode
    refs = []
    for k in range(G):
        r = reg[:, :, k]
        s = st[None, :]
        th = r[..., 0]
        a = r[..., 1] * s
        left = _expect(r[..., 2:2 + ALONG_BINS], 1.0) * s
        right = _expect(r[..., 2 + ALONG_BINS:2 + 2 * ALONG_BINS], 1.0) * s
        thick = _expect(r[..., 2 + 2 * ALONG_BINS:], 1.0) * (s / 2)
        c, sn = th.cos(), th.sin()
        du = (right - left) / 2
        refs.append(torch.stack([pts[None, :, 0] + du * c - a * sn, pts[None, :, 1] + du * sn + a * c,
                                 left + right, thick, th], -1))
    ref = torch.stack(refs, 2)
    assert torch.allclose(got, ref, atol=1e-4, rtol=1e-5)


def test_nms_keep_near_and_timer_threadsafe():
    from concurrent.futures import ThreadPoolExecutor
    from openobb.models import openobb3
    from openobb.models.openobb3 import nms_keep_near, probiou
    from openobb.speed import nms_timer

    g = torch.Generator().manual_seed(42)
    N, C = 300, 7
    b = torch.stack([
        torch.rand(N, generator=g) * 400,
        torch.rand(N, generator=g) * 400,
        torch.rand(N, generator=g) * 40 + 5,
        torch.rand(N, generator=g) * 15 + 3,
        (torch.rand(N, generator=g) - 0.5) * math.pi,
    ], -1)
    lab = torch.randint(0, C, (N,), generator=g)
    got = nms_keep_near(b, lab, 0.5)
    # Exact all-pairs reference
    j, i = torch.triu_indices(N, N, offset=1)
    same = lab[j] == lab[i]
    j, i = j[same], i[same]
    worst = torch.zeros(N, dtype=b.dtype)
    if len(i):
        worst.scatter_reduce_(0, i, probiou(b[j], b[i]).to(b.dtype), "amax", include_self=True)
    assert torch.equal(got, worst <= 0.5)

    # Verify concurrent nms_timer threads restore original fast_nms cleanly with zero hook leak
    orig = openobb3.fast_nms
    def worker(_):
        for _ in range(20):
            with nms_timer("cpu"):
                pass
    with ThreadPoolExecutor(max_workers=4) as ex:
        list(ex.map(worker, range(4)))
    assert openobb3.fast_nms is orig


def test_hsv_lut_is_bit_exact():
    from openobb.data.dota import DotaPatches
    rng = np.random.default_rng(7)
    img = rng.integers(0, 256, (128, 128, 3), dtype=np.uint8)
    ds = object.__new__(DotaPatches)
    ds.hsv = (0.015, 0.7, 0.4)
    np.random.seed(123)
    got = ds._hsv(img)
    np.random.seed(123)
    gain = 1.0 + np.random.uniform(-1.0, 1.0, 3) * np.asarray(ds.hsv, dtype=np.float64)
    hsv = cv2.cvtColor(np.ascontiguousarray(img), cv2.COLOR_BGR2HSV).astype(np.float64)
    hue = np.mod(hsv[..., 0] + (gain[0] - 1.0) * 180.0, 180.0)
    sat = np.minimum(hsv[..., 1] * gain[1], 255.0)
    val = np.minimum(hsv[..., 2] * gain[2], 255.0)
    ref = cv2.cvtColor(np.stack((hue, sat, val), axis=-1).astype(np.uint8), cv2.COLOR_HSV2BGR)
    assert np.array_equal(got, ref)


def test_vectorized_polys_to_obb_matches_minarearect():
    from openobb.data.dota import polys_to_obb
    from openobb.ops.obb import obb2poly
    rng = np.random.default_rng(0)
    obbs = np.stack([
        rng.uniform(20, 500, 100),
        rng.uniform(20, 500, 100),
        rng.uniform(10, 120, 100),
        rng.uniform(3, 40, 100),
        rng.uniform(-math.pi / 2, math.pi / 2, 100),
    ], axis=1).astype(np.float32)
    polys = obb2poly(obbs).astype(np.float32)
    got = polys_to_obb(polys)
    # Compare reconstructed corners (invariant to 180-deg / square ambiguity)
    p_got = obb2poly(got).reshape(-1, 4, 2)
    p_ref = polys.reshape(-1, 4, 2)
    for a, b in zip(p_got, p_ref):
        d = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=-1).min(axis=1).max()
        assert d < 1e-2


def test_lazy_scored_candidates_matches_full_v23():
    from openobb.models.openobb18 import OpenOBB23
    torch.manual_seed(0)
    # Use non-tied logits (distinct per anchor) at img_size=256 so M < N lazy path runs without exact-tie ambiguity
    m = OpenOBB23("s", num_classes=4, img_size=256, max_det=100, groups=[0, 0, 1, 2]).eval()
    with torch.no_grad():
        for h in m.head.cls:
            h[-1].weight.normal_(0, 0.5)
            h[-1].bias.normal_(-2.0, 0.5)
        for mod in m.modules():
            if isinstance(mod, torch.nn.BatchNorm2d):
                mod.running_mean.normal_(0, 0.1)
                mod.running_var.uniform_(0.5, 1.5)
        m.snap.gain.fill_(0.02)
        m.snap.rot_gain.fill_(0.02)
        m.nms_conf = 0.25                                        # triggers M < N lazy path
        x = torch.rand(1, 3, 256, 256)
        out_fast = m(x)
        out_ref = m.select(*m.scored_candidates(x))
    assert torch.allclose(out_fast["pred_logits"], out_ref["pred_logits"], atol=1e-4)
    assert torch.allclose(out_fast["pred_boxes"], out_ref["pred_boxes"], atol=1e-4)


def test_model_ema_cached_update_matches_fresh():
    from openobb.engine import ModelEMA
    torch.manual_seed(0)
    m = torch.nn.Sequential(torch.nn.Conv2d(3, 8, 3), torch.nn.BatchNorm2d(8))
    ema1 = ModelEMA(m, decay=0.99, warmups=10)
    ema2 = ModelEMA(m, decay=0.99, warmups=10)
    for _ in range(5):
        with torch.no_grad():
            for p in m.parameters():
                p.add_(torch.randn_like(p) * 0.1)
        ema1.update(m)
        ema2._cache_id = None                                # force re-bind every step
        ema2.update(m)
    for k in ema1.module.state_dict():
        assert torch.equal(ema1.module.state_dict()[k], ema2.module.state_dict()[k]), k


def test_direct_fast_and_batched_predict(tmp_path):
    from openobb import OpenOBB
    from openobb.models.openobb18 import OpenOBB23
    torch.manual_seed(0)
    m = OpenOBB23("s", num_classes=3, img_size=128, max_det=50, groups=[0, 1, 2])
    p = tmp_path / "v23s.pt"
    torch.save({"model": m.state_dict(), "classes": ["a", "b", "c"],
                "args": {"arch": "v23", "size": "s", "img": 128, "fit": True, "groups": "0,1,2",
                         "infer_head": "o2m", "nms_iou": 0.5}}, p)
    imgs = [np.full((128, 128, 3), 240, np.uint8), np.full((128, 128, 3), 200, np.uint8)]
    cv2.rectangle(imgs[0], (20, 40), (100, 48), (0, 0, 0), -1)
    cv2.rectangle(imgs[1], (30, 20), (38, 110), (0, 0, 0), -1)
    model = OpenOBB(str(p))
    r1 = model.predict(imgs, conf=0.05, batch=1, verbose=False)
    r2 = model.predict(imgs, conf=0.05, batch=2, verbose=False)
    assert len(r1) == len(r2) == 2
    for a, b in zip(r1, r2):
        assert a.obb.data.shape == b.obb.data.shape
        if len(a.obb.data):
            assert torch.allclose(a.obb.data, b.obb.data, atol=1e-3)


def test_parse_devices():
    from openobb.cli import RECIPE18, RECIPE23, RECIPE24, _parse_devices
    assert _parse_devices(None) == []
    assert _parse_devices("cpu") == []
    assert _parse_devices(0) == ["0"]
    assert _parse_devices("0,1") == ["0", "1"]
    assert _parse_devices([0, 1]) == ["0", "1"]
    # Training compile is off by default (opt-in via compile=True)
    for rec in (RECIPE18, RECIPE23, RECIPE24):
        assert not rec.get("compile", False)


def test_cgroup_limits_and_plan_revision(tmp_path):
    from openobb import gpu
    from openobb.cli import _ram_bytes, _usable_cpus
    (tmp_path / "cpu.max").write_text("200000 100000\n")
    assert _usable_cpus(str(tmp_path)) <= 2
    (tmp_path / "memory.max").write_text(str(8 * 2**30))
    (tmp_path / "memory.current").write_text(str(5 * 2**30))
    (tmp_path / "memory.stat").write_text(f"inactive_file {1 * 2**30}\nactive_file {1 * 2**30}\n")
    assert _ram_bytes(str(tmp_path)) <= 5 * 2**30
    assert gpu.PLAN_REVISION >= 2
    assert gpu.cached_plan(torch.nn.Conv2d(3, 3, 3), "cpu") is None

