"""F119 round 3 (Kaggle T4): ways to fuse OpenOBB23-x's many small ops without retraining, on the same input.

python bench3.py CFG   CFG: eager | compile | compile_mat | trt
Times the network up to the NMS (openobb.export.ExportNet: the graph the ONNX runtime runs) on one real page resized
to long side 1280 (928 x 1280 after the 32-padding), batch 1, and checks that the top scores match the eager fp32 net.
"""
import glob
import json
import os
import statistics
import subprocess
import sys
import time

CFG = sys.argv[1]
ROOT = os.path.dirname(os.path.abspath(__file__))
for sub in ("src", "imgs"):
    if not os.path.isdir(os.path.join(ROOT, sub)) and os.path.exists(os.path.join(ROOT, sub + ".zip")):
        import shutil
        work = "/kaggle/working/ds"
        if not os.path.isdir(os.path.join(work, sub)):
            shutil.unpack_archive(os.path.join(ROOT, sub + ".zip"), os.path.join(work, sub))
        for f in os.listdir(ROOT):
            if not os.path.exists(os.path.join(work, f)) and not f.endswith(".zip"):
                os.symlink(os.path.join(ROOT, f), os.path.join(work, f))
        ROOT = work
sys.path.insert(0, os.path.join(ROOT, "src"))
CKPT = glob.glob(os.path.join(ROOT, "*.pt"))[0]
IMG = sorted(glob.glob(os.path.join(ROOT, "imgs", "*.png")))[1]
os.environ["OPENOBB_AUTOTUNE"] = "0"

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from openobb import gpu  # noqa: E402
from openobb.export import ExportNet, _nms_value  # noqa: E402
from openobb.predict import PAD_BGR, load_model, rect_shape  # noqa: E402

dev = torch.device("cuda", 0)
img = cv2.imread(IMG)
h, w = img.shape[:2]
s = 1280 / max(h, w)
img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
H, W = rect_shape(*img.shape[:2], 1280)
x = np.full((1, H, W, 3), PAD_BGR, np.uint8)
x[0, :img.shape[0], :img.shape[1]] = img
xt = torch.from_numpy(x).to(dev)
res = {"cfg": CFG, "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "input": [H, W]}


def bench(fn, warmup=5, runs=30):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000)
    return round(statistics.median(ts), 1)


if CFG == "yolo_net":                                                # YOLO26x-obb network, half, same input
    from ultralytics import YOLO
    ym = YOLO("yolo26x-obb.pt").model.fuse().to(dev).half().eval()   # as its predictor runs it (fused BN)
    yx = xt.flip(-1).permute(0, 3, 1, 2).half() / 255.0
    def yrun():
        with torch.no_grad():
            return ym(yx)
    res["net_ms"] = bench(yrun)
    print("RESULT " + json.dumps(res), flush=True)
    sys.exit(0)

m, names, a = load_model(CKPT, dev)
net = ExportNet(m, _nms_value(m), int(getattr(m, "max_det", 1000))).eval()
with torch.no_grad():
    gpu.set_layout(m, False)
    ref = net(xt)[0][0, :200].float().cpu()                         # eager fp32 top-200 ranking scores

if CFG in ("eager", "compile", "compile_mat"):
    plan = gpu.rule_plan(dev)
    gpu.set_layout(m, plan.channels_last)
    f = net
    if CFG != "eager":
        t0 = time.perf_counter()
        f = torch.compile(net, mode="default" if CFG == "compile" else "max-autotune-no-cudagraphs")
    def run():
        with torch.no_grad(), torch.autocast("cuda", dtype=plan.dtype or torch.float32, enabled=plan.dtype is not None):
            return f(xt)
    out = run()
    if CFG != "eager":
        res["compile_s"] = round(time.perf_counter() - t0, 1)
    res["plan"] = plan.label
    res["net_ms"] = bench(run)
    top = out[0][0, :200].float().cpu()
elif CFG == "trt":
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "tensorrt", "onnx", "onnxscript"], check=False)
    import tensorrt as trt
    from openobb.export import export
    onnx_path = export(CKPT, out="/kaggle/working/m.onnx", imgsz=1280)
    res["trt"] = trt.__version__
    log = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(log)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, log)
    if not parser.parse_from_file(str(onnx_path)):
        raise SystemExit("ONNX parse failed: " + "; ".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    cfg = builder.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
    cfg.set_flag(trt.BuilderFlag.FP16)
    prof = builder.create_optimization_profile()
    prof.set_shape("images", (1, 64, 64, 3), (1, H, W, 3), (1, 1280, 1280, 3))
    cfg.add_optimization_profile(prof)
    t0 = time.perf_counter()
    ser = builder.build_serialized_network(network, cfg)
    res["build_s"] = round(time.perf_counter() - t0, 1)
    eng = trt.Runtime(log).deserialize_cuda_engine(ser)
    ctx = eng.create_execution_context()
    ctx.set_input_shape("images", tuple(xt.shape))
    bufs = {}
    tdt = {trt.float32: torch.float32, trt.float16: torch.float16, trt.int32: torch.int32, trt.int64: torch.int64,
           trt.uint8: torch.uint8}
    for i in range(eng.num_io_tensors):
        n = eng.get_tensor_name(i)
        if eng.get_tensor_mode(n) == trt.TensorIOMode.INPUT:
            bufs[n] = xt
        else:
            bufs[n] = torch.empty(tuple(ctx.get_tensor_shape(n)), dtype=tdt[eng.get_tensor_dtype(n)], device=dev)
        ctx.set_tensor_address(n, bufs[n].data_ptr())
    stream = torch.cuda.current_stream().cuda_stream

    def run():
        ctx.execute_async_v3(stream)
    run()
    torch.cuda.synchronize()
    res["net_ms"] = bench(run)
    top = bufs["rank"][0, :200].float().cpu()
res["top200_max_abs_diff_vs_fp32"] = round(float((top - ref).abs().max()), 4)
res["top_scores"] = [round(float(v), 3) for v in top[:5]]
print("RESULT " + json.dumps(res), flush=True)
