"""openobb.gpu: each GPU architecture gets its own precision / layout / flags (F119). Runs on the CPU with a fake GPU."""
import json
import warnings

import pytest
import torch

from openobb import gpu


def _info(cap, name="GPU", arch=("sm_75", "sm_80", "sm_86", "sm_89", "sm_90", "sm_100", "sm_120")):
    return gpu.GpuInfo(0, name, cap, 8.0, gpu.build_supports(cap, arch), tuple(arch))


@pytest.fixture
def fake_gpu(monkeypatch):
    def make(cap, name="GPU", **kw):
        info = _info(cap, name, **kw)
        monkeypatch.setattr(gpu, "gpu_info", lambda d: info)
        return info
    for k in (gpu.AMP_ENV, gpu.BENCHMARK_ENV, gpu.AUTOTUNE_ENV, gpu.LAYOUT_ENV):
        monkeypatch.delenv(k, raising=False)
    return make


def test_build_supports():
    assert gpu.build_supports((7, 5), ["sm_75", "sm_86"])
    assert gpu.build_supports((8, 9), ["sm_80", "sm_86"])            # sm_86 SASS runs on sm_89
    assert not gpu.build_supports((7, 5), ["sm_80", "sm_90"])        # Turing without sm_75 code
    assert gpu.build_supports((7, 5), ["sm_80", "compute_70"])       # PTX JIT
    assert not gpu.build_supports((9, 1), ["sm_90a"])
    assert gpu.build_supports((12, 0), ["sm_100", "sm_120"])
    assert gpu.build_supports((6, 1), [])                            # unknown build: trusted


def test_turing_gets_fp16_not_emulated_bf16(fake_gpu):
    fake_gpu((7, 5), "NVIDIA GeForce RTX 2070 SUPER")
    assert gpu.amp_dtype("cuda") == torch.float16
    assert gpu.native_bf16("cuda") is None
    p = gpu.rule_plan("cuda")
    assert p.dtype == torch.float16 and p.channels_last
    labels = {c.label for c in gpu.candidates("cuda")}
    assert labels == {"fp16+NHWC", "fp16+NCHW"}               # fp32 (2.9x slower on a T4) is only the fallback


@pytest.mark.parametrize("cap", [(8, 0), (8, 6), (8, 9), (9, 0), (12, 0)])
def test_ampere_and_newer_use_bf16(fake_gpu, cap):
    fake_gpu(cap)
    assert gpu.amp_dtype("cuda") == torch.bfloat16
    assert {c.label for c in gpu.candidates("cuda")} == {"bf16+NHWC", "bf16+NCHW"}


def test_pascal_rule_is_fp32_and_autotune_tries_fp16(fake_gpu):
    fake_gpu((6, 1), arch=("sm_61",))
    assert gpu.amp_dtype("cuda") is None
    assert gpu.rule_plan("cuda") == gpu.Plan(None, False, "rule")
    # no tensor cores: fp16 is 2x fp32 on a P100 but ~1/64 on a GTX 1080, so autotune times both (F119)
    assert {c.label for c in gpu.candidates("cuda")} == {"fp32+NCHW", "fp16+NCHW"}
    assert not gpu.compile_ok("cuda")


def test_env_overrides(fake_gpu, monkeypatch):
    fake_gpu((7, 5))
    monkeypatch.setenv(gpu.AMP_ENV, "bf16")                           # not native on Turing -> automatic choice
    with pytest.warns(UserWarning, match="no native bf16"):
        assert gpu.amp_dtype("cuda") == torch.float16
    monkeypatch.setenv(gpu.AMP_ENV, "fp32")
    assert gpu.amp_dtype("cuda") is None
    monkeypatch.setenv(gpu.AMP_ENV, "auto")
    monkeypatch.setenv(gpu.LAYOUT_ENV, "0")
    assert not gpu.rule_plan("cuda").channels_last
    assert {c.channels_last for c in gpu.candidates("cuda")} == {False}


def test_cpu_plan():
    assert gpu.gpu_info("cpu") is None
    assert gpu.amp_dtype("cpu") is None
    assert gpu.rule_plan("cpu") == gpu.Plan(None, False, "rule")
    assert gpu.resolve_device("cpu").type == "cpu"


def test_configure_flags(fake_gpu, monkeypatch):
    old = (torch.backends.cudnn.benchmark, torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    try:
        fake_gpu((8, 9))
        torch.backends.cudnn.benchmark = False
        gpu.configure("cuda")
        assert torch.backends.cudnn.benchmark and torch.backends.cuda.matmul.allow_tf32
        monkeypatch.setenv(gpu.BENCHMARK_ENV, "0")
        gpu.configure("cuda")
        assert not torch.backends.cudnn.benchmark
        gpu.configure("cuda", train=True)                             # training always autotunes
        assert torch.backends.cudnn.benchmark
    finally:
        (torch.backends.cudnn.benchmark, torch.backends.cuda.matmul.allow_tf32,
         torch.backends.cudnn.allow_tf32) = old


def test_resolve_device_falls_back_without_kernels(monkeypatch):
    info = _info((7, 5), "Old", arch=("sm_80", "sm_90", "sm_120"))
    monkeypatch.setattr(gpu, "gpu_info", lambda d: info)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    with pytest.warns(UserWarning, match="sm_75"):
        assert gpu.resolve_device("cuda:0").type == "cpu"


def test_finite():
    assert gpu.finite({"a": torch.zeros(2), "b": [torch.ones(1)], "n": torch.tensor([1])})
    assert not gpu.finite({"a": torch.tensor([float("nan")])})
    assert not gpu.finite([torch.tensor([float("inf")])])


class _Dense(torch.nn.Module):
    """Stand-in for a dense OpenOBB model (has run_head)."""
    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(3, 4, 3)

    def run_head(self, *a):
        return None

    def forward(self, x):
        return {"pred_logits": self.conv(x)}


def test_forward_falls_back_to_fp32_on_fp16_overflow(fake_gpu, monkeypatch):
    fake_gpu((7, 5))
    m = _Dense()
    calls = []

    class _AC:                                                        # autocast("cuda") is not usable on a CPU box
        def __init__(self, **kw):
            pass

        def __enter__(self):
            calls.append("fp16")

        def __exit__(self, *a):
            return False
    monkeypatch.setattr(torch, "autocast", _AC)
    outs = iter([{"x": torch.tensor([float("inf")])}, {"x": torch.tensor([1.0])}])
    with pytest.warns(UserWarning, match="fp32 from now on"):
        out = gpu.forward(m, gpu.Plan(torch.float16, False), "cuda", lambda: next(outs))
    assert out["x"].item() == 1.0 and calls == ["fp16"]
    assert m._openobb_plan.dtype is None and m._openobb_plan.source == "fallback"


def test_plan_for_autotune_picks_fastest_and_caches(fake_gpu, monkeypatch, tmp_path):
    fake_gpu((8, 9), "NVIDIA GeForce RTX 4060")
    monkeypatch.setenv("OPENOBB_CACHE", str(tmp_path))
    ms = {"bf16+NHWC": 30.0, "bf16+NCHW": 20.0}
    monkeypatch.setattr(gpu, "_time", lambda model, plan, dev, fn, **kw: ms[plan.label])
    monkeypatch.setattr(torch.nn.Module, "to", lambda self, *a, **k: self)   # no real layout change on the CPU
    m = _Dense()
    p = gpu.plan_for(m, torch.device("cuda", 0), lambda: m(torch.zeros(1, 3, 8, 8)), verbose=False)
    assert p.label == "bf16+NCHW" and p.source == "tuned"
    assert gpu.plan_for(m, "cuda", None) is p                         # decided once per model object
    data = json.loads((tmp_path / "gpu_plans.json").read_text())
    assert len(data) == 1 and next(iter(data.values()))["channels_last"] is False
    m2 = _Dense()                                                     # another process / model object: cache hit
    monkeypatch.setattr(gpu, "_time", lambda *a, **k: pytest.fail("cached plan must not be re-timed"))
    p2 = gpu.plan_for(m2, torch.device("cuda", 0), lambda: None, verbose=False)
    assert p2.label == "bf16+NCHW" and p2.source == "cache"


def test_plan_for_without_tuning(fake_gpu, monkeypatch):
    fake_gpu((7, 5))
    monkeypatch.setattr(torch.nn.Module, "to", lambda self, *a, **k: self)
    monkeypatch.setenv(gpu.AUTOTUNE_ENV, "0")
    m = _Dense()
    assert gpu.plan_for(m, torch.device("cuda", 0), lambda: None) == gpu.Plan(torch.float16, True, "rule")
    m2 = _Dense()
    m2._openobb_compiled = True
    monkeypatch.delenv(gpu.AUTOTUNE_ENV)
    assert gpu.plan_for(m2, torch.device("cuda", 0), lambda: None).source == "rule"


def test_autotune_stops_slow_candidates(fake_gpu, monkeypatch):
    fake_gpu((8, 9))
    calls = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: None)
    clock = iter(range(0, 10**6, 1))
    monkeypatch.setattr(gpu.time, "perf_counter", lambda: next(clock))    # every call: 1 s later -> 1000 ms / run

    class _AC:
        def __init__(self, **kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False
    monkeypatch.setattr(torch, "autocast", _AC)
    monkeypatch.setattr(torch.nn.Module, "to", lambda self, *a, **k: self)
    gpu._time(_Dense(), gpu.Plan(torch.bfloat16, True), "cuda", lambda: calls.append(1) or {}, best=100.0)
    assert len(calls) == 2                                            # 1 warm-up + 1 timed run, then stopped
