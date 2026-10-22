"""Run on the Colab VM with `colab exec -s NAME -f vm_bench.py`. Throughput of gen_dataset.py for several worker counts.
Reads /content/job.json: {"bench": [1, 2, 4, 8], "episodes_per_worker": 4, "substeps": 0, "split": "ind_train"}.
Each worker count generates workers * episodes_per_worker episodes (video included) in /content/bench/w<W>. The rate is the sum over workers of
(episodes - 1) / (time between the first and the last episode of that worker), so the start-up of a worker (about 4 s) is not counted."""
import glob
import json
import os
import shutil
import subprocess
import threading
import time

job = json.load(open("/content/job.json"))
env = dict(os.environ, LD_LIBRARY_PATH="/usr/lib64-nvidia:" + os.environ.get("LD_LIBRARY_PATH", ""), EGL_GPU="0", PYTHONPATH="/content/pyflex", OMP_NUM_THREADS="1")
env.pop("DISPLAY", None)
extra = ["--substeps", str(job["substeps"])] if job.get("substeps") else []
split = job.get("split", "ind_train")
rows = []
for W in job["bench"]:
    out = f"/content/bench/w{W}"
    shutil.rmtree(out, ignore_errors=True)
    n = W * job.get("episodes_per_worker", 4)
    smi = []
    stop = threading.Event()

    def sample():
        while not stop.is_set():
            r = subprocess.run("nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits", shell=True, capture_output=True, text=True)
            try:
                u, m = [float(v) for v in r.stdout.split(",")]
                smi.append((u, m, os.getloadavg()[0]))
            except Exception:
                pass
            time.sleep(3)

    th = threading.Thread(target=sample, daemon=True); th.start()
    t0 = time.time()
    procs = [subprocess.Popen(["/content/py39/bin/python", "/content/clothsim/gen_dataset.py", out, "--splits", split, "--n", str(n), "--worker", str(w), "--workers", str(W)] + extra,
                              env=env, stdout=open(f"/content/logs/bench_w{W}_{w}.log", "w"), stderr=subprocess.STDOUT) for w in range(W)]
    codes = [p.wait() for p in procs]
    wall = time.time() - t0
    stop.set(); th.join()
    rate, rec = 0.0, []
    for f in glob.glob(out + "/gen_log_*.jsonl"):
        L = [json.loads(l) for l in open(f)]
        ok = [r for r in L if not r.get("failed")]
        rec += ok
        if len(ok) > 1:
            rate += (len(ok) - 1) / (ok[-1]["t_end"] - ok[0]["t_end"])
    fails = sum(1 for f in glob.glob(out + "/gen_log_*.jsonl") for l in open(f) if json.loads(l).get("failed"))
    mean = lambda k: sum(r[k] for r in rec) / max(len(rec), 1)
    u = [s[0] for s in smi[2:-1]] or [0]
    row = dict(workers=W, episodes=len(rec), unstable=fails, wall_s=round(wall, 1), eps_per_s=round(rate, 3), s_per_ep_per_worker=round(W / rate, 2) if rate else None,
               t_phys=round(mean("t_phys"), 2), t_render=round(mean("t_render"), 2), t_enc=round(mean("t_enc"), 2), gpu_util_mean=round(sum(u) / len(u), 1),
               gpu_mem_mb=max([s[1] for s in smi] or [0]), load1=round(max([s[2] for s in smi] or [0]), 1), exit_codes=sorted(set(codes)))
    rows.append(row)
    print(json.dumps(row), flush=True)
json.dump(rows, open("/content/bench_result.json", "w"), indent=1)
print("BENCH_DONE")
