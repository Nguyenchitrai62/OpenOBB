"""F119 accuracy check on a GPU: does the automatic precision (fp16 on Turing, bf16 on sm_80+), the GPU resize and
torch.compile change OpenOBB23-x's accuracy? 53 val pages of Wall_Color, two rulers:

  official   `openobb val` (openobb.cli.val, the ruler of F107: 0.798 / 0.526 on the G4)
  deploy     OpenOBB.predict (GPU resize + plan of openobb.gpu, conf 0.001, max_det 300) scored by openobb.eval.ultra

python acc.py CFG     CFG: fp32 | auto | compile     -> one JSON line starting with RESULT
"""
import glob
import json
import os
import sys
import time

CFG = sys.argv[1]
ROOT = os.path.dirname(os.path.abspath(__file__))
for sub in ("src", "imgs", "val"):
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
VAL = os.path.join(ROOT, "val")                           # val/images/*.png, val/labels/*.txt (YOLO-OBB, normalised)
os.environ["OPENOBB_CACHE"] = f"/kaggle/working/cache_acc_{CFG}"
if CFG == "fp32":
    os.environ["OPENOBB_AMP"] = "fp32"
COMPILE = True if CFG == "compile" else False

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from openobb import OpenOBB  # noqa: E402
from openobb.eval.ultra import evaluate_ultra  # noqa: E402

NAMES = ["wall", "note", "door", "slide_door", "double_door", "wall_300", "junction"]
res = {"cfg": CFG, "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__}

# ---- official ruler: openobb val on a data.yaml whose train and val are the 53 val pages
work = f"/kaggle/working/data_{CFG}"
os.makedirs(work, exist_ok=True)
for d in ("images", "labels"):
    for split in ("train", "val"):
        p = os.path.join(work, d, split)
        if not os.path.exists(p):
            os.makedirs(os.path.dirname(p), exist_ok=True)
            os.symlink(os.path.join(VAL, d), p)
yaml = os.path.join(work, "data.yaml")
with open(yaml, "w") as f:
    f.write(f"path: {work}\ntrain: images/train\nval: images/val\nnc: 7\nnames:\n"
            + "".join(f"  {i}: {n}\n" for i, n in enumerate(NAMES)))
from openobb.cli import val  # noqa: E402
t0 = time.perf_counter()
off = val(CKPT, yaml, compile=COMPILE, cache_dir=f"/kaggle/working/prep_{CFG}")
u = off["ultra"]
res["official"] = {"mAP50": round(u["mAP50"], 4), "mAP50_95": round(u["mAP50_95"], 4),
                   "classes": {c: [round(v["AP50"], 3), round(v["AP50_95"], 3)] for c, v in u["classes"].items()},
                   "s": round(time.perf_counter() - t0, 1)}

# ---- deploy path: OpenOBB.predict on the original pages
m = OpenOBB(CKPT)
imgs = sorted(glob.glob(os.path.join(VAL, "images", "*.png")))
gts, dets = {}, {c: ([], [], []) for c in NAMES}
m.predict(cv2.imread(imgs[0]), device=0, conf=0.001, max_det=300, verbose=False, compile=COMPILE)
for p in imgs:
    img = cv2.imread(p)
    h, w = img.shape[:2]
    key = os.path.splitext(os.path.basename(p))[0]
    lab = os.path.join(VAL, "labels", key + ".txt")
    objs = []
    for line in open(lab).read().split("\n") if os.path.exists(lab) else []:
        v = line.split()
        if len(v) >= 9:
            q = np.array(v[1:9], np.float64).reshape(4, 2) * [w, h]
            objs.append((q.reshape(-1), NAMES[int(v[0])], 0))
    gts[key] = objs
    r = m.predict(img, conf=0.001, max_det=300, verbose=False)[0]
    xy = r.obb.xyxyxyxy.cpu().numpy().reshape(-1, 8)
    for c, s, q in zip(r.obb.cls.cpu().numpy().astype(int), r.obb.conf.cpu().numpy(), xy):
        ids, sc, pl = dets[NAMES[c]]
        ids.append(key), sc.append(float(s)), pl.append(q)
dets = {c: (ids, np.array(sc), np.array(pl).reshape(-1, 8)) for c, (ids, sc, pl) in dets.items()}
d = evaluate_ultra(dets, gts, NAMES, conf=0.001, max_det=300, extras=False)
res["deploy"] = {"mAP50": round(d["mAP50"], 4), "mAP50_95": round(d["mAP50_95"], 4),
                 "classes": {c: [round(v["AP50"], 3), round(v["AP50_95"], 3)] for c, v in d["classes"].items()}}
res["plan"] = m.model._openobb_plan.label + f" ({m.model._openobb_plan.source})"
print("RESULT " + json.dumps(res), flush=True)
