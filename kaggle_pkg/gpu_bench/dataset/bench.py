"""F119 benchmark: OpenOBB23-x inference on an older GPU (Kaggle T4, Turing sm_75 like the RTX 2070 SUPER), the old path
(bf16 autocast + NHWC, cuDNN heuristics) vs the new automatic one (openobb.gpu) vs YOLO26x-obb, same images, batch 1.

python bench.py CFG      (one config per process, so cuDNN / autotune state never leaks between configs)
CFG: old | old_bench | auto | fp16_nhwc | fp16_nchw | fp32_nchw | fp32_nhwc | bf16_nhwc | bf16_nchw | yolo | yolo_half
Prints one JSON line starting with RESULT.
"""
import glob
import json
import os
import statistics
import sys
import time

CFG = sys.argv[1]
ROOT = os.path.dirname(os.path.abspath(__file__))
for sub in ("src", "imgs"):                     # folders uploaded with --dir-mode zip may arrive still zipped
    if not os.path.isdir(os.path.join(ROOT, sub)) and os.path.exists(os.path.join(ROOT, sub + ".zip")):
        import shutil
        work = "/kaggle/working/ds"
        if not os.path.isdir(os.path.join(work, sub)):
            shutil.unpack_archive(os.path.join(ROOT, sub + ".zip"), os.path.join(work, sub))
        for f in os.listdir(ROOT):
            if not os.path.exists(os.path.join(work, f)) and not f.endswith(".zip"):
                os.symlink(os.path.join(ROOT, f), os.path.join(work, f))
        ROOT = work
IMGS = sorted(glob.glob(os.path.join(ROOT, "imgs", "*.png")))
CKPT = glob.glob(os.path.join(ROOT, "*.pt"))[0]
ROUNDS = int(os.environ.get("BENCH_ROUNDS", "4"))

os.environ["OPENOBB_CACHE"] = f"/kaggle/working/cache_{CFG}"       # autotune starts cold for every config
if CFG == "old":
    os.environ["OPENOBB_CUDNN_BENCHMARK"] = "0"                       # the old predict never enabled it
COMPILE = {"c_def": "default", "c_mat": "max-autotune-no-cudagraphs", "c_mat_static": "max-autotune-no-cudagraphs",
           "c_ro_static": "reduce-overhead", "c_def_static": "default"}.get(CFG, False)
if CFG.endswith("_static"):
    os.environ["OPENOBB_COMPILE_DYNAMIC"] = "0"
if CFG == "auto_cpupre":                                              # F119: the old CPU resize / flip / padding
    os.environ["OPENOBB_GPU_PREPROCESS"] = "0"
if CFG not in ("auto", "auto_cpupre"):
    os.environ["OPENOBB_AUTOTUNE"] = "0"
sys.path.insert(0, os.path.join(ROOT, "src"))

import cv2  # noqa: E402
import torch  # noqa: E402

imgs = [cv2.imread(p) for p in IMGS]
res = {"cfg": CFG, "gpu": torch.cuda.get_device_name(0), "cap": torch.cuda.get_device_capability(0),
       "torch": torch.__version__, "cudnn": torch.backends.cudnn.version()}

if CFG == "profile":                                                 # per-part times of one forward (fp16 on a T4)
    from openobb.profile import profile_parts
    profile_parts(CKPT, imgsz=1280, batch=1, runs=20, device="cuda:0", detail=True)
    sys.exit(0)
if CFG.startswith("yolo"):
    from ultralytics import YOLO                                     # baseline only, never shipped
    m = YOLO("yolo26x-obb.pt")
    half = CFG == "yolo_half"

    def run(im):
        r = m.predict(im, imgsz=1280, half=half, device=0, verbose=False)[0]
        return len(r.obb)
else:
    from openobb import OpenOBB, gpu
    m = OpenOBB(CKPT)
    t0 = time.perf_counter()
    m.predict(imgs[0], device=0, verbose=False, compile=COMPILE)     # load (+ autotune / torch.compile)
    res["first_call_s"] = round(time.perf_counter() - t0, 2)
    plans = {"old": (torch.bfloat16, True), "old_bench": (torch.bfloat16, True),
             "fp16_nhwc": (torch.float16, True), "fp16_nchw": (torch.float16, False),
             "fp32_nhwc": (None, True), "fp32_nchw": (None, False),
             "bf16_nhwc": (torch.bfloat16, True), "bf16_nchw": (torch.bfloat16, False)}
    if CFG in plans:
        dt, cl = plans[CFG]
        m.model._openobb_plan = gpu.Plan(dt, cl, "forced")
        gpu.set_layout(m.model, cl)
    if CFG.startswith("old"):                                         # the old predict: plain bf16 autocast, no checks
        def old_forward(model, plan, device, fn):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return fn()
        gpu.forward = old_forward
    res["plan"] = m.model._openobb_plan.label + f" ({m.model._openobb_plan.source})"
    res["runtime"] = gpu.describe(torch.device("cuda", 0), m.model._openobb_plan)

    def run(im):
        return len(m.predict(im, verbose=False)[0].obb)

    if CFG == "breakdown":                       # where a page's time goes (each part timed with a CUDA sync)
        import collections
        import openobb.predict as P
        acc = collections.defaultdict(float)

        def timed(name, fn):
            def w(*a, **k):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                r = fn(*a, **k)
                torch.cuda.synchronize()
                acc[name] += time.perf_counter() - t0
                return r
            return w
        net = m.model
        net.scored_candidates = timed("network (scored_candidates)", net.scored_candidates)
        net.select = timed("NMS (select)", net.select)
        _pi = timed("predict_image", P.predict_image)

        def pi(*a, **k):                                              # stage timer inside predict_image
            k.setdefault("info", {})["timing"] = True
            r = _pi(*a, **k)
            for n, v in k["info"].pop("timing_ms", {}).items():
                acc["  stage: " + n] += v / 1000
            return r
        P.predict_image = pi
        P.merge_dets = timed("merge_dets (tile merge)", P.merge_dets)
        import openobb.ops.resize as RZ
        RZ.resize_area = timed("  resize_area (GPU)", RZ.resize_area)
        P.postprocess = timed("  postprocess (top-k, to CPU)", P.postprocess)
        P.obb2poly = timed("  obb2poly", P.obb2poly)
        gpu.finite = timed("  fp16 finite check", gpu.finite)       # the rest of predict_image: page upload, padding
        acc["total"] = 0.0
        run = timed("total", run)

for im in imgs[:3]:                                                  # warm-up (cuDNN kernel search per shape)
    run(im)
if CFG == "breakdown":
    acc.clear()                                                      # drop the warm-up
times, counts = [], []
for _ in range(ROUNDS):
    for im in imgs:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        counts.append(run(im))
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)
if not CFG.startswith("yolo"):
    res["plan_after"] = m.model._openobb_plan.label + f" ({m.model._openobb_plan.source})"
res.update(ms_median=round(statistics.median(times), 1), ms_mean=round(statistics.mean(times), 1),
           boxes=counts[:len(imgs)], images=len(imgs), runs=len(times),
           shapes=sorted({im.shape[:2] for im in imgs}))
if CFG == "breakdown":                                               # page upload: pageable vs pinned memory
    big = max(imgs, key=lambda a: a.size)
    def up_pageable():
        return torch.from_numpy(big).to("cuda")
    pinned = torch.from_numpy(big).pin_memory()
    def up_pinned():
        return pinned.to("cuda", non_blocking=True)
    def up_pin_copy():
        return torch.from_numpy(big).pin_memory().to("cuda", non_blocking=True)
    for name, fn in (("pageable", up_pageable), ("pinned (buffer ready)", up_pinned), ("pin + copy", up_pin_copy)):
        fn(); torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(10):
            fn()
        torch.cuda.synchronize()
        res[f"upload_{name}_ms ({big.nbytes / 2**20:.0f} MB)"] = round((time.perf_counter() - t0) * 100, 2)
    res["breakdown_ms_per_page"] = {k: round(v / len(times) * 1000, 1) for k, v in acc.items()}
print("RESULT " + json.dumps(res), flush=True)
