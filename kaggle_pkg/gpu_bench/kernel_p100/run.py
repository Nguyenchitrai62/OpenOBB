"""Kaggle kernel, F119 final round: accuracy (acc.py) and steady-state speed (bench.py) of OpenOBB23-x vs YOLO26x on
this GPU. Set PRE_INSTALL to a pip command to run first (e.g. a PyTorch build for an older GPU)."""
import glob
import json
import os
import subprocess
import sys

PRE_INSTALL = os.environ.get("PRE_INSTALL", "pip install -q torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu126")   # sm_60 kernels (Kaggle torch is cu130: Turing+)
JOBS = [("bench.py", c) for c in ("auto", "yolo_half", "yolo")] + \
       [("acc.py", c) for c in ("fp32", "auto")]
if PRE_INSTALL:
    cmd = PRE_INSTALL.split()
    subprocess.run([sys.executable, "-m"] + cmd if cmd[0] == "pip" else cmd, check=False)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics", "shapely"], check=False)
subprocess.run(["nvidia-smi"], check=False)
os.makedirs("/kaggle/working/logs", exist_ok=True)
rows = []
for script, cfg in JOBS:
    path = glob.glob(f"/kaggle/input/**/{script}", recursive=True)[0]
    p = subprocess.run([sys.executable, path, cfg], capture_output=True, text=True,
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES="0"))
    name = f"{script[:-3]}_{cfg}"
    with open(f"/kaggle/working/logs/{name}.txt", "w") as f:
        f.write(f"exit {p.returncode}\n--- stdout\n{p.stdout}\n--- stderr\n{p.stderr}")
    print(f"===== {name} (exit {p.returncode})\n{p.stdout[-1500:]}\n{p.stderr[-1500:]}", flush=True)
    for line in p.stdout.splitlines():
        if line.startswith("RESULT "):
            rows.append(dict(json.loads(line[7:]), job=name))
json.dump(rows, open("/kaggle/working/final_results.json", "w"), indent=1)
