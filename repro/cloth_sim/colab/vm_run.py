"""Run on the Colab VM with `colab exec -s NAME -f vm_run.py`. Reads /content/job.json:
  {"out": "/content/cloth_sim", "splits": "ind_train,...", "n": 0, "first": 0, "workers": 8, "substeps": 0, "merge": true}
Starts `workers` gen_dataset.py processes (CPython 3.9 venv), waits for them, merges the metadata (system Python, torch) and writes /content/JOB_DONE.
Episodes that already exist are skipped, so the same job can be started again after an interruption."""
import json
import os
import subprocess
import sys
import time

job = json.load(open("/content/job.json"))
out, W = job["out"], int(job["workers"])
env = dict(os.environ, LD_LIBRARY_PATH="/usr/lib64-nvidia:" + os.environ.get("LD_LIBRARY_PATH", ""), EGL_GPU="0", PYTHONPATH="/content/pyflex", OMP_NUM_THREADS="1")
env.pop("DISPLAY", None)
os.makedirs("/content/logs", exist_ok=True)
if os.path.exists("/content/JOB_DONE"):
    os.remove("/content/JOB_DONE")
procs = []
for w in range(W):
    cmd = ["/content/py39/bin/python", "/content/clothsim/gen_dataset.py", out, "--splits", job["splits"], "--worker", str(w), "--workers", str(W),
           "--first", str(job.get("first", 0))]
    if job.get("n"):
        cmd += ["--n", str(job["n"])]
    if job.get("substeps"):
        cmd += ["--substeps", str(job["substeps"])]
    procs.append(subprocess.Popen(cmd, env=env, stdout=open(f"/content/logs/worker_{w}.log", "a"), stderr=subprocess.STDOUT))
t0 = time.time()
while any(p.poll() is None for p in procs):
    n = sum(len([f for f in os.listdir(os.path.join(out, d)) if f.endswith(".mp4") and not f.endswith(".part.mp4")]) for d in os.listdir(out) if os.path.isdir(os.path.join(out, d))) if os.path.isdir(out) else 0
    print(f"{time.time() - t0:6.0f} s  {n} videos", flush=True)
    time.sleep(30)
codes = [p.returncode for p in procs]
print("worker exit codes", codes, f"{time.time() - t0:.0f} s", flush=True)
if any(codes):
    print("FAILED; see /content/logs/worker_*.log", flush=True)
    for w, c in enumerate(codes):
        if c:
            print(f"--- worker {w}\n" + open(f"/content/logs/worker_{w}.log").read()[-1500:], flush=True)
    sys.exit(1)
if job.get("merge", True):
    r = subprocess.run([sys.executable, "/content/clothsim/merge_meta.py", out], capture_output=True, text=True)
    print(r.stdout, r.stderr[-1500:], flush=True)
open("/content/JOB_DONE", "w").write(str(time.time()))
