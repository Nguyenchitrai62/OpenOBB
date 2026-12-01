"""OpenOBB vs YOLO26x-obb inference speed on this machine's GPU, steady state (F119).

Same measurement as the Kaggle / Colab benchmark (kaggle_pkg/gpu_bench/bench.py): whole drawing pages, batch 1, the
long side resized to 1280, warm-up excluded, median per page; every config runs in its own process (no cuDNN /
compile state shared). Startup cost (model load, autotune, torch.compile) is reported but not counted.

    pip install -e .            # this repo (OpenOBB)
    pip install ultralytics     # only for the YOLO baseline (research use, never part of openobb/)
    python tools/gpu_bench.py --model openobb23x_new.pt --images pages/ [--compile] [--yolo yolo26x-obb.pt]

--images: a folder of page images (PNG / JPG), e.g. the 53 val pages of Wall_Color. --compile adds OpenOBB with
compile=True (max-autotune: 3-4 min of compiling first). --no-yolo skips YOLO. Prints a table and writes
gpu_bench_<gpu>.json next to the working directory.
"""
import argparse
import glob
import json
import os
import statistics
import subprocess
import sys
import time


def worker(a):
    import cv2
    import torch
    files = sorted(sum((glob.glob(os.path.join(a.images, e)) for e in ("*.png", "*.jpg", "*.jpeg")), []))
    imgs = [cv2.imread(p) for p in files[:a.max_images]]
    res = {"cfg": a.worker, "gpu": torch.cuda.get_device_name(0), "cap": list(torch.cuda.get_device_capability(0)),
           "torch": torch.__version__, "images": len(imgs)}
    t0 = time.perf_counter()
    if a.worker.startswith("yolo"):
        from ultralytics import YOLO
        m = YOLO(a.yolo)
        half = a.worker == "yolo_half"

        def run(im):
            return len(m.predict(im, imgsz=a.imgsz, half=half, device=0, verbose=False)[0].obb)
    else:
        from openobb import OpenOBB, gpu
        m = OpenOBB(a.model)
        comp = True if a.worker == "openobb_compile" else False
        m.predict(imgs[0], device=0, verbose=False, compile=comp)

        def run(im):
            return len(m.predict(im, verbose=False)[0].obb)
    for im in imgs[:3]:
        run(im)                                                  # warm-up (+ cuDNN search, autotune, compile)
    res["startup_s"] = round(time.perf_counter() - t0, 1)
    if not a.worker.startswith("yolo"):
        p = m.model._openobb_plan
        res["plan"] = f"{p.label} ({p.source})"
        res["runtime"] = gpu.describe(torch.device("cuda", 0), p)
    times, boxes = [], []
    for _ in range(a.rounds):
        for im in imgs:
            torch.cuda.synchronize()
            t = time.perf_counter()
            boxes.append(run(im))
            torch.cuda.synchronize()
            times.append((time.perf_counter() - t) * 1000)
    res.update(ms_median=round(statistics.median(times), 1), ms_mean=round(statistics.mean(times), 1),
               boxes_first_round=boxes[:len(imgs)])
    print("RESULT " + json.dumps(res), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True, help="OpenOBB checkpoint (.pt), e.g. openobb23x_new.pt")
    ap.add_argument("--images", required=True, help="folder of page images")
    ap.add_argument("--yolo", default="yolo26x-obb.pt", help="YOLO weights (downloaded by ultralytics if missing)")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--max-images", type=int, default=20)
    ap.add_argument("--compile", action="store_true", help="also OpenOBB with compile=True (3-4 min first)")
    ap.add_argument("--no-yolo", action="store_true")
    ap.add_argument("--worker", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.worker:
        return worker(a)
    cfgs = ["openobb"] + (["openobb_compile"] if a.compile else []) + ([] if a.no_yolo else ["yolo_half", "yolo"])
    rows = []
    for c in cfgs:
        print(f"--- {c} ...", flush=True)
        p = subprocess.run([sys.executable, os.path.abspath(__file__), "--worker", c] + sys.argv[1:],
                           capture_output=True, text=True)
        got = [json.loads(l[7:]) for l in p.stdout.splitlines() if l.startswith("RESULT ")]
        if not got:
            print(f"{c} failed (exit {p.returncode}):\n{p.stderr[-2000:]}", flush=True)
            continue
        rows.append(got[0])
        print(f"    {got[0]['ms_median']} ms / page (startup {got[0]['startup_s']} s) {got[0].get('plan', '')}", flush=True)
    if not rows:
        return
    ref = next((r["ms_median"] for r in rows if r["cfg"] == "yolo_half"), None)
    r0 = rows[0]
    print(f"\n{r0['gpu']} (sm_{r0['cap'][0]}{r0['cap'][1]}), torch {r0['torch']}, {r0['images']} pages, imgsz {a.imgsz}")
    print(f"{'config':<18}{'ms / page':>10}{'vs YOLO half':>15}   plan")
    for r in rows:
        rel = f"{r['ms_median'] / ref:.2f}x" if ref else "-"
        print(f"{r['cfg']:<18}{r['ms_median']:>10}{rel:>15}   {r.get('plan', '')}")
    out = f"gpu_bench_{r0['gpu'].replace(' ', '_')}.json"
    with open(out, "w") as f:
        json.dump(rows, f, indent=1)
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
