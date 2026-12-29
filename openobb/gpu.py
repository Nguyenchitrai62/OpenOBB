"""Runtime GPU detection: one place that decides device, precision, memory layout and CUDA flags for any GPU.

Why (user 2026-11-30, F119): OpenOBB-x was ~10% slower than YOLO26x on the RTX PRO 6000 Blackwell (Colab G4) but ~1.8x
slower on an RTX 2070 SUPER (Turing, sm_75) and an RTX 4060 (Ada, sm_89). The inference path had been tuned on the G4
only, and three of its choices were Blackwell-only assumptions:

1. bf16 autocast on every CUDA GPU. Turing / Volta have no bf16 tensor cores: bf16 there is emulated (slow), and
   ``torch.cuda.is_bf16_supported()`` still answers True (it counts emulation), so training picked it too.
2. ``cudnn.benchmark`` was on in every speed measurement (colab/speed_gpu.py, ``openobb profile``, the val inside
   training) but never in ``predict`` / the service. Without it cuDNN picks conv kernels by heuristic, and for the
   depthwise / large-kernel convs that dominate this model (HGNetv2 stage 3, LSK) those picks are tuned for the
   newest GPUs. So the "10%" was measured with autotuned kernels, the deployment ran without them.
3. channels_last (NHWC) always on a GPU. It paid off on the G4 (F97), but whether NHWC or NCHW is faster for
   depthwise convs depends on the GPU and cuDNN version.

Rules (each GPU picks its own path; nothing to configure):

- device: a CUDA GPU this PyTorch build has no kernels for (``torch.cuda.get_arch_list()``), or that fails a tiny
  smoke test, falls back to the CPU with a clear warning instead of crashing;
- precision: native bf16 (sm_80+: Ampere, Ada, Hopper, Blackwell) -> bf16; fp16 tensor cores (sm_70 / sm_75: Volta,
  Turing incl. T4 / RTX 20xx) -> fp16, with every output checked for inf / NaN and the batch redone in fp32 (weights
  trained in bf16 can overflow fp16); older -> fp32. ``OPENOBB_AMP=bf16|fp16|fp32`` forces one;
- flags: TF32 where it exists (sm_80+); ``cudnn.benchmark`` on (training and inference;
  ``OPENOBB_CUDNN_BENCHMARK=0`` turns it off for inference: each new input shape then skips the one-off tuning);
- autotune: the first batch a dense model (v12+) sees on a GPU times the candidate plans (precision x NCHW / NHWC) on
  that real input and keeps the fastest; the choice is cached per GPU + PyTorch + model in
  ``~/.cache/openobb/gpu_plans.json``, so later processes skip it. ``OPENOBB_AUTOTUNE=0`` uses the rules only;
- torch.compile only on sm_70+ (Triton's minimum).
"""
from __future__ import annotations

import json
import os
import re
import time
import warnings
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

AMP_ENV = "OPENOBB_AMP"
BENCHMARK_ENV = "OPENOBB_CUDNN_BENCHMARK"
AUTOTUNE_ENV = "OPENOBB_AUTOTUNE"
LAYOUT_ENV = "OPENOBB_CHANNELS_LAST"            # 1 / 0 forces NHWC / NCHW (no autotune of the layout)
_OFF = ("fp32", "float32", "off", "none", "0", "false", "no")

#: messages of kernels / dtypes a GPU or a PyTorch build does not support (worth one retry in fp32)
_PRECISION_ERRORS = re.compile(
    r"bfloat16|bf16|\bsm_?\d{2,3}\b|not (?:be )?supported|no kernel image|CUBLAS_STATUS_(?:NOT_SUPPORTED|ARCH_MISMATCH)|"
    r"CUDNN_STATUS_(?:NOT_SUPPORTED|ARCH_MISMATCH)|compute capability|cuda capability",
    re.IGNORECASE,
)


class NonFiniteOutput(RuntimeError):
    """fp16 inference produced inf / NaN (weights trained in bf16 can overflow fp16): redo it in fp32."""


@dataclass(frozen=True)
class GpuInfo:
    index: int
    name: str
    capability: tuple
    memory_gb: float
    kernels: bool                  # this PyTorch build ships SASS or PTX that runs on the device
    arch_list: tuple

    @property
    def sm(self) -> str:
        return f"sm_{self.capability[0]}{self.capability[1]}"

    @property
    def bf16(self) -> bool:        # native bf16 tensor cores (bf16 on Turing / Volta is emulated)
        return tuple(self.capability) >= (8, 0)

    @property
    def fp16(self) -> bool:        # fp16 tensor cores
        return tuple(self.capability) >= (7, 0)

    @property
    def tf32(self) -> bool:
        return tuple(self.capability) >= (8, 0)

    @property
    def compile_ok(self) -> bool:  # Triton needs sm_70+
        return tuple(self.capability) >= (7, 0)


@dataclass(frozen=True)
class Plan:
    """How a model runs on a device: autocast dtype (None = fp32) and NHWC weights or not."""
    dtype: object = None
    channels_last: bool = False
    source: str = "rule"           # rule | tuned | cache | env | fallback

    @property
    def label(self) -> str:
        return f"{dtype_name(self.dtype)}+{'NHWC' if self.channels_last else 'NCHW'}"


def _arch_num(tag):
    """'sm_86' -> ('sm', (8, 6), False); 'compute_120' -> ('compute', (12, 0), False); 'sm_90a' -> ('sm', (9, 0), True)."""
    m = re.fullmatch(r"(sm|compute)_(\d+)([a-z]?)", str(tag).strip())
    if not m:
        return None
    n = int(m.group(2))
    return m.group(1), (n // 10, n % 10), bool(m.group(3))


def build_supports(capability, arch_list) -> bool:
    """Whether a PyTorch build compiled for ``arch_list`` runs on a GPU of ``capability``.

    SASS (``sm_XY``) runs on the same major with an equal or higher minor (sm_80 code runs on sm_86); arch-specific
    variants (``sm_90a``) only on that exact GPU; PTX (``compute_XY``) is JIT-compiled for any newer GPU.
    An empty list (unknown build) is trusted."""
    tags = [t for t in (arch_list or []) if t]
    if not tags:
        return True
    cap = tuple(capability)
    for t in tags:
        parsed = _arch_num(t)
        if parsed is None:
            continue
        kind, (maj, mnr), specific = parsed
        if kind == "sm" and maj == cap[0] and (mnr == cap[1] if specific else mnr <= cap[1]):
            return True
        if kind == "compute" and not specific and (maj, mnr) <= cap:
            return True
    return False


def _index(device) -> int:
    import torch
    dev = torch.device(device)
    return dev.index if dev.index is not None else torch.cuda.current_device()


@lru_cache(maxsize=None)
def _gpu_info(index: int) -> GpuInfo:
    import torch
    p = torch.cuda.get_device_properties(index)
    cap = (int(p.major), int(p.minor))
    try:
        arch = tuple(torch.cuda.get_arch_list())
    except Exception:  # noqa: BLE001
        arch = ()
    return GpuInfo(index, str(p.name), cap, round(p.total_memory / 2**30, 1), build_supports(cap, arch), arch)


def gpu_info(device):
    """Capabilities of a CUDA device (None for the CPU / MPS)."""
    import torch
    if torch.device(device).type != "cuda":
        return None
    return _gpu_info(_index(device))


@lru_cache(maxsize=None)
def _smoke(index: int):
    """A matmul and a conv on the device: None when they work, else the error text."""
    import torch
    try:
        dev = torch.device("cuda", index)
        a = torch.randn(64, 64, device=dev)
        (a @ a).sum().item()
        x = torch.randn(1, 3, 32, 32, device=dev)
        torch.nn.functional.conv2d(x, torch.randn(8, 3, 3, 3, device=dev)).sum().item()
        return None
    except Exception as exc:  # noqa: BLE001
        return f"{type(exc).__name__}: {exc}"


def resolve_device(device=None):
    """'auto' | None | 'cpu' | 0 | '0' | 'cuda' | 'cuda:1' | '0,1' | 'mps' -> torch.device with an explicit cuda index,
    checked: a GPU this PyTorch build cannot run falls back to the CPU with a warning."""
    import torch
    if device in (None, "", "auto"):
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if isinstance(device, int) or (isinstance(device, str) and device.strip().isdigit()):
        device = f"cuda:{int(device)}"
    if isinstance(device, str) and "," in device:                 # '0,1': single-process inference uses the first
        device = f"cuda:{int(device.split(',')[0])}"
    dev = torch.device(device)
    if dev.type != "cuda":
        return dev
    if not torch.cuda.is_available():
        warnings.warn(f"device={device!r}: CUDA is not available in this PyTorch build, running on the CPU", stacklevel=2)
        return torch.device("cpu")
    if dev.index is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    info = gpu_info(dev)
    err = None if info.kernels else (f"this PyTorch build has kernels for {', '.join(info.arch_list) or '?'}, "
                                     f"not for {info.sm}")
    err = err or _smoke(info.index)
    if err:
        warnings.warn(f"GPU {info.name} ({info.sm}) cannot run this PyTorch build ({err}); running on the CPU. "
                      f"Install a PyTorch wheel built for {info.sm} to use the GPU.", stacklevel=2)
        return torch.device("cpu")
    return dev


def _env_amp():
    mode = str(os.environ.get(AMP_ENV, "auto")).strip().lower()
    if mode in ("", "auto"):
        return "auto"
    if mode in _OFF:
        return "fp32"
    if mode in ("bf16", "bfloat16"):
        return "bf16"
    if mode in ("fp16", "float16", "half"):
        return "fp16"
    raise ValueError(f"{AMP_ENV}={mode!r}: use auto, bf16, fp16 or fp32")


def amp_dtype(device, override=None):
    """Autocast dtype for ``device`` (None = fp32 / autocast off): native bf16 -> bf16, fp16 tensor cores -> fp16,
    else fp32. ``override`` (or OPENOBB_AMP) forces bf16 / fp16 / fp32; bf16 on a GPU without it is ignored."""
    import torch
    info = gpu_info(device)
    if info is None:
        return None
    mode = _env_amp() if override is None else str(override).strip().lower()
    if mode in _OFF:
        return None
    if mode in ("bf16", "bfloat16"):
        if info.bf16:
            return torch.bfloat16
        warnings.warn(f"{AMP_ENV}=bf16: {info.name} ({info.sm}) has no native bf16, using the automatic choice",
                      stacklevel=2)
    elif mode in ("fp16", "float16", "half"):
        return torch.float16
    if info.bf16:
        return torch.bfloat16
    if info.fp16:
        return torch.float16
    return None


def native_bf16(device):
    """torch.bfloat16 on a GPU with native bf16, else None (fp32): for frozen teachers, where fp16 could overflow."""
    import torch
    info = gpu_info(device)
    return torch.bfloat16 if info is not None and info.bf16 else None


def configure(device, *, train: bool = False) -> None:
    """CUDA flags for the device: TF32 where it exists; cuDNN autotuning on (inference: OPENOBB_CUDNN_BENCHMARK=0
    turns it off)."""
    import torch
    info = gpu_info(device)
    if info is None:
        return
    if info.tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    env = os.environ.get(BENCHMARK_ENV)
    torch.backends.cudnn.benchmark = True if train or env is None else env.strip().lower() not in _OFF


def channels_last_ok(device, dtype) -> bool:
    """Rule without measurement: NHWC weights on tensor cores in half precision; fp32 on a GPU stays NCHW."""
    import torch
    info = gpu_info(device)
    if info is None:
        return False
    return info.fp16 and dtype in (torch.float16, torch.bfloat16)


def _env_layout():
    v = os.environ.get(LAYOUT_ENV)
    if v is None or v.strip().lower() in ("", "auto"):
        return None
    return v.strip().lower() not in _OFF


def rule_plan(device, amp=True) -> Plan:
    """The plan without timing anything (CPU: fp32, NCHW)."""
    dtype = amp_dtype(device) if amp else None
    cl = _env_layout()
    return Plan(dtype, channels_last_ok(device, dtype) if cl is None else (cl and gpu_info(device) is not None),
                "rule")


def candidates(device, amp=True):
    """Plans worth timing on this GPU: the precision(s) its tensor cores run natively x NCHW / NHWC."""
    import torch
    info = gpu_info(device)
    if info is None or not amp:
        return [rule_plan(device, amp)]
    # one precision per GPU: bf16 where native (fp16 is no faster and can overflow bf16-trained weights); fp16 on
    # Turing / Volta (fp32 there was 2.9x slower on a T4, F119; it stays the fallback when fp16 overflows)
    dtype = amp_dtype(device)
    cl = _env_layout()
    if dtype is None and _env_amp() == "auto":
        # before Volta there are no tensor cores, and fp16 is either 2x fp32 (P100, sm_60) or ~1/64 of it (GTX 10xx,
        # sm_61): only timing tells, so both are tried (fp16 inf / NaN still falls back to fp32 at run time)
        return [Plan(None, False, "tuned"), Plan(torch.float16, False, "tuned")]
    # NHWC only in half precision: fp32 + NHWC was 5x slower than fp32 + NCHW on a T4 (F119)
    layouts = [cl] if cl is not None else ([True, False] if dtype is not None else [False])
    return list(dict.fromkeys(Plan(dtype, c and info.fp16 and dtype is not None, "tuned") for c in layouts))


def compile_ok(device) -> bool:
    info = gpu_info(device)
    return info is None or info.compile_ok


def dtype_name(dtype) -> str:
    import torch
    return {torch.bfloat16: "bf16", torch.float16: "fp16"}.get(dtype, "fp32")


def describe(device, plan=None) -> str:
    """One log line: 'cuda:0 NVIDIA GeForce RTX 4060 (sm_89, 8.0 GB) | bf16+NCHW (tuned) | tf32 on | cudnn.benchmark on'."""
    import torch
    info = gpu_info(device)
    if info is None:
        return f"{torch.device(device).type} ({torch.get_num_threads()} threads) | fp32"
    p = f" | {plan.label} ({plan.source})" if plan is not None else ""
    return (f"cuda:{info.index} {info.name} ({info.sm}, {info.memory_gb} GB){p} | "
            f"tf32 {'on' if torch.backends.cudnn.allow_tf32 and info.tf32 else 'off'} | "
            f"cudnn.benchmark {'on' if torch.backends.cudnn.benchmark else 'off'}")


# ---------------------------------------------------------------- running a model with a plan

def set_layout(model, channels_last: bool):
    import torch
    return model.to(memory_format=torch.channels_last if channels_last else torch.contiguous_format)


def _floats(out):
    import torch
    if isinstance(out, torch.Tensor):
        yield out
    elif isinstance(out, dict):
        for v in out.values():
            yield from _floats(v)
    elif isinstance(out, (list, tuple)):
        for v in out:
            yield from _floats(v)


def finite(out) -> bool:
    """Every floating tensor of a model output (dict / list / tensor) is finite (one device sync)."""
    import torch
    ts = [t for t in _floats(out) if t.is_floating_point() and t.numel()]
    if not ts:
        return True
    return bool(torch.stack([torch.isfinite(t).all() for t in ts]).all())


def forward(model, plan: Plan, device, fn):
    """fn() under the plan's autocast. fp16 output with inf / NaN, or a dtype / kernel this GPU refuses -> warning,
    the model switches to fp32 for good (``model._openobb_plan``) and the batch is redone."""
    import torch
    dev = torch.device(device)
    if plan.dtype is None or dev.type != "cuda":
        return fn()
    try:
        with torch.autocast(device_type="cuda", dtype=plan.dtype):
            out = fn()
        if plan.dtype == torch.float16 and not finite(out):
            raise NonFiniteOutput("fp16 output has inf / NaN")
        return out
    except Exception as exc:  # noqa: BLE001
        if not (isinstance(exc, NonFiniteOutput) or _PRECISION_ERRORS.search(str(exc))):
            raise
        warnings.warn(f"{dtype_name(plan.dtype)} failed on {gpu_info(dev).name} ({type(exc).__name__}: "
                      f"{str(exc)[:160]}); running this model in fp32 from now on", stacklevel=3)
        model._openobb_plan = Plan(None, plan.channels_last, "fallback")
        return fn()


def _cache_path() -> Path:
    root = os.environ.get("OPENOBB_CACHE")
    return (Path(root) if root else Path.home() / ".cache" / "openobb") / "gpu_plans.json"


#: bump whenever runtime speed changes can flip which layout/precision wins, so stale cache entries re-measure
PLAN_REVISION = 2


def _key(model, device) -> str:
    import torch
    info = gpu_info(device)
    n = sum(p.numel() for p in model.parameters())
    cudnn = torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else 0
    return f"r{PLAN_REVISION}|{info.name}|{info.sm}|torch {torch.__version__}|cudnn {cudnn}|{type(model).__name__}|{n}"


def _load_cache() -> dict:
    try:
        return json.loads(_cache_path().read_text())
    except Exception:  # noqa: BLE001
        return {}


def _save_cache(key, plan: Plan, times: dict):
    try:
        p = _cache_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        data = _load_cache()
        data[key] = {"dtype": dtype_name(plan.dtype), "channels_last": plan.channels_last,
                     "ms": {k: round(v, 2) for k, v in times.items()}}
        p.write_text(json.dumps(data, indent=1))
    except Exception:  # noqa: BLE001        - a read-only home: tune again next time
        pass


def _from_name(name):
    import torch
    return {"bf16": torch.bfloat16, "fp16": torch.float16}.get(name)


def _time(model, plan, device, fn, warmup=1, runs=3, best=None):
    """Median ms of fn under the plan. A candidate already 1.5x slower than `best` (ms) after one timed run stops."""
    import torch
    set_layout(model, plan.channels_last)
    out = None
    with torch.autocast(device_type="cuda", dtype=plan.dtype or torch.float32, enabled=plan.dtype is not None):
        for _ in range(warmup):                # the first call also runs cuDNN's kernel search for this shape
            out = fn()
        torch.cuda.synchronize(device)
        ts = []
        for _ in range(runs):
            t0 = time.perf_counter()
            out = fn()
            torch.cuda.synchronize(device)
            ts.append(time.perf_counter() - t0)
            if best is not None and ts[-1] * 1000 > 1.5 * best:
                break
    if plan.dtype is not None and not finite(out):
        raise NonFiniteOutput("non-finite output")
    return sorted(ts)[len(ts) // 2] * 1000


def cached_plan(model, device, amp=True):
    """Cached autotuned plan for `model` on `device`, or None when not yet measured."""
    import torch
    dev = torch.device(device)
    if dev.type != "cuda" or not amp:
        return None
    cands = candidates(dev, amp)
    hit = _load_cache().get(_key(model, dev))
    if hit is not None and any(c.channels_last == hit["channels_last"] and dtype_name(c.dtype) == hit["dtype"]
                               for c in cands):
        return Plan(_from_name(hit["dtype"]), bool(hit["channels_last"]), "cache")
    return None


def plan_for(model, device, fn=None, amp=True, verbose=True) -> Plan:
    """The plan of `model` on `device`, decided once per model object: cache -> autotune on fn (the real first batch)
    -> rules. fn=None or no dense model / compiled / OPENOBB_AUTOTUNE=0 -> rules."""
    import torch
    plan = getattr(model, "_openobb_plan", None)
    if plan is not None:
        return plan if amp or plan.dtype is None else Plan(None, plan.channels_last, plan.source)
    dev = torch.device(device)
    rule = rule_plan(dev, amp)
    cands = candidates(dev, amp)
    tune = (dev.type == "cuda" and amp and fn is not None and len(cands) > 1 and hasattr(model, "run_head")
            and not getattr(model, "_openobb_compiled", False)
            and os.environ.get(AUTOTUNE_ENV, "1").strip().lower() not in _OFF)
    if not tune:
        plan = rule
    else:
        key = _key(model, dev)
        hit = _load_cache().get(key)
        if hit is not None and any(c.channels_last == hit["channels_last"] and dtype_name(c.dtype) == hit["dtype"]
                                   for c in cands):
            plan = Plan(_from_name(hit["dtype"]), bool(hit["channels_last"]), "cache")
        else:
            times = {}
            first = (rule.dtype, rule.channels_last)                  # the rule plan first: the bar to beat
            for c in sorted(cands, key=lambda c: (c.dtype, c.channels_last) != first):
                try:
                    times[c] = _time(model, c, dev, fn, best=min(times.values()) if times else None)
                except Exception as exc:  # noqa: BLE001
                    if not (isinstance(exc, NonFiniteOutput) or _PRECISION_ERRORS.search(str(exc))):
                        raise
            best = min(times, key=times.get) if times else None
            plan = Plan(best.dtype, best.channels_last, "tuned") if best else rule
            _save_cache(key, plan, {c.label: t for c, t in times.items()})
            if verbose and times:
                print(f"gpu: {gpu_info(dev).name} ({gpu_info(dev).sm}) autotune "
                      + ", ".join(f"{c.label} {t:.1f} ms" for c, t in times.items()) + f" -> {plan.label}", flush=True)
    if dev.type == "cuda" and hasattr(model, "run_head"):
        set_layout(model, plan.channels_last)
    model._openobb_plan = plan
    return plan
