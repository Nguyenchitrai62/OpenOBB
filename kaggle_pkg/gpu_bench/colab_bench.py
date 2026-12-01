"""F119: the Kaggle benchmark (kernel/run.py: bench.py speed + acc.py accuracy) on a Colab GPU, for the architectures
Kaggle does not have: L4 (Ada sm_89, as RTX 40xx / L40S) and G4 (RTX PRO 6000 Blackwell sm_120, as RTX 50xx).

py -3.12 kaggle_pkg/gpu_bench/colab_bench.py L4 G4 [--hours 4]
Colab is often out of GPUs: every few minutes it asks for each GPU still to do and runs whichever it gets, until all
are done or the time is up. Each session is stopped at the end (also on errors). Results: out_colab_<gpu>/.
"""
import sys
import tarfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "tools"))
import cx  # noqa: E402

PAYLOAD = HERE / "out_colab_payload" / "payload.tgz"
REMOTE_DS = "/kaggle/input/openobb-gpu-bench"


def build_payload():
    if PAYLOAD.exists():
        return PAYLOAD
    PAYLOAD.parent.mkdir(parents=True, exist_ok=True)
    ds = HERE / "dataset"
    with tarfile.open(PAYLOAD, "w:gz", compresslevel=1) as t:
        for p in ("src", "imgs", "val", "bench.py", "acc.py"):
            t.add(ds / p, arcname=f"ds/{p}", filter=lambda i: None if "__pycache__" in i.name else i)
        for pt in ds.glob("*.pt"):
            t.add(pt, arcname=f"ds/{pt.name}")
        t.add(HERE / "kernel" / "run.py", arcname="run.py")
    return PAYLOAD


LAUNCH = f"""
import os, subprocess, tarfile, shutil
os.makedirs('{REMOTE_DS}', exist_ok=True)
with tarfile.open('/content/payload.tgz') as t:
    t.extractall('/content/p')
for f in os.listdir('/content/p/ds'):
    dst = os.path.join('{REMOTE_DS}', f)
    if not os.path.exists(dst):
        shutil.move(os.path.join('/content/p/ds', f), dst)
os.makedirs('/kaggle/working', exist_ok=True)
log = open('/kaggle/working/run.log', 'w')
subprocess.Popen(['python3', '/content/p/run.py'], stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
print({cx.MARK!r} + '1')
"""

POLL = f"""
import os, json
done = os.path.exists('/kaggle/working/final_results.json')
tail = open('/kaggle/working/run.log').read()[-300:] if os.path.exists('/kaggle/working/run.log') else ''
print({cx.MARK!r} + json.dumps([done, tail]))
"""

PACK = f"""
import tarfile, os
with tarfile.open('/kaggle/working/res.tgz', 'w:gz') as t:
    for p in ('final_results.json', 'logs', 'run.log'):
        if os.path.exists('/kaggle/working/' + p):
            t.add('/kaggle/working/' + p, arcname=p)
print({cx.MARK!r} + str(os.path.getsize('/kaggle/working/res.tgz')))
"""


def acquire(gpu, name):
    """One request for a VM -> True when it is ready (no capacity: False, nothing left behind)."""
    try:
        cx.new(name, gpu)
        return True
    except cx.ColabError as e:
        print(f"[{name}] no VM: {str(e).strip().splitlines()[-1][:110]}", flush=True)
        cx.stop(name)
        return False


def run_on(gpu, name, payload):
    """The benchmark on an acquired session; always stops it."""
    out = HERE / f"out_colab_{gpu.lower()}"
    t0 = time.time()
    try:
        cx.put(name, payload, "/content/payload.tgz")
        cx.exec_json(name, LAUNCH, timeout=900)
        print(f"[{name}] started after {time.time() - t0:.0f} s", flush=True)
        deadline = time.time() + 100 * 60
        while time.time() < deadline:
            time.sleep(60)
            try:
                done, tail = cx.exec_json(name, POLL, timeout=180)
            except Exception as e:  # noqa: BLE001     - a hung exec: try again next minute
                print(f"[{name}] poll failed: {e}", flush=True)
                continue
            last = tail.strip().splitlines()[-1] if tail.strip() else ""
            print(f"[{name}] {time.time() - t0:.0f} s: {last}"[:200], flush=True)
            if done:
                break
        size = int(cx.exec_json(name, PACK, timeout=300))
        out.mkdir(parents=True, exist_ok=True)
        cx.get(name, "/kaggle/working/res.tgz", out / "res.tgz", size=size)
        with tarfile.open(out / "res.tgz") as t:
            t.extractall(out)
        print(f"[{name}] done in {(time.time() - t0) / 60:.1f} min -> {out}", flush=True)
    finally:
        cx.stop(name)
        print(f"[{name}] stopped, balance {cx.balance()}", flush=True)


def main():
    args = sys.argv[1:]
    hours = float(args[args.index("--hours") + 1]) if "--hours" in args else 4.0
    todo = [a.upper() for a in args if a.upper() in ("T4", "L4", "G4", "A100", "H100")]
    payload = build_payload()
    print(f"payload {payload.stat().st_size / 2**20:.0f} MB, balance {cx.balance()}, todo {todo}", flush=True)
    end = time.time() + hours * 3600
    while todo and time.time() < end:
        for gpu in list(todo):
            name = f"f119-bench-{gpu.lower()}"
            if acquire(gpu, name):
                try:
                    run_on(gpu, name, payload)
                    todo.remove(gpu)
                except Exception as e:  # noqa: BLE001     - VM lost mid-run: ask again later
                    print(f"[{name}] failed: {e}", flush=True)
        if todo:
            time.sleep(180)
    print(f"finished; not done: {todo or 'none'}", flush=True)


if __name__ == "__main__":
    main()
