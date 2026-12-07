"""LC6-patch tier rule, version 2: design 9 with design 15's memory condition (design.md 24e0de738d4ba95c, lab-snap f4cf467b; Designer 2026-12-01; Coder 2026-12-01).
dino_wm env, GPU (CPU for tests). The passed lc6p_train.py (SHA256SUMS_stage1) is not changed: this file imports it and calls its bench unchanged.

The tiers (lc6p_train.TIERS: batch 24, 12, 8 with clips of 13; batch 8 with clips of 10) are benched in order (PT-A, lc6p_train.bench, 100 steps per phase). While a
bench runs, a thread reads this GPU's nvidia-smi memory.free once a second (FREE_INTERVAL_S) and the compute processes on the GPU (pid, name, used MiB).
  - the step window: from the bench's first training step (the first call of lc6p_train.step_fn, the real phase's warm-up) to the end of the bench; it holds the real
    phase and the one-batch phase. min_free_mib_steps = the smallest free of the samples in that window (design 15: "bench 의 100 step 동안 초마다 잰 free 의
    가장 작은 값"); min_free_mib_bench = the smallest free over the whole bench call (narrative).
  - a tier fits (design 9 + 15): no error, peak <= 22 GiB, PT-A projected hours <= the limit (24), min_free_mib_steps >= 2,048 MiB, at least one sample in the step
    window and no gap of more than MAX_GAP_S s between samples there (Coder: a missed second could hide a dip; a gap makes the tier not fit and is written down).
  - when a sample in the step window is below 2,048 MiB, the next training step raises and the bench ends early (error "free below the floor"; the tier does not fit).
    This shortens the time below the floor; Hardware's guard (memfloor_gpu<g>.py, 2 s polls) may still stop the process first.
  - other_processes: every compute process on this GPU other than this one, with its largest used MiB over the bench, also printed to the log (design 15).
The GPU is found by this process's pid in nvidia-smi --query-compute-apps (its gpu_uuid) after CUDA starts; when that fails, the single CUDA_VISIBLE_DEVICES value is
given to nvidia-smi -i. No GPU found -> exit 2 (the condition cannot be checked).
Progress: <out>.partial.json after each tier and before each bench ("started"). If the process ends inside a bench (the guard's SIGTERM, a crash), starting again
stops with exit 2 and names the tier: when Hardware's guard/STOPPED_gpu<g> shows the guard stopped that bench (free below 2,048 MiB), start again with
--guard_stopped <tier> --guard_record <that file>: the tier is written as not fitting (stopped_by_guard, the file's path and sha256) and the next tier is benched.
Tiers already in the partial file are not benched again. The first fitting tier is chosen and written to --out (the same "chosen" as version 1, so
lc6p_train.py combine reads it); none -> exit 3.
usage (cwd thread0-clothsize, env sourced):
  python results/lc6_patch/lc6p_tier_v2.py --out tier_seed0.json [--limit_hours 24] [--steps 100] [--workers 6] [--guard_stopped 1 --guard_record FILE]
"""
import argparse
import gc
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lc6p_train as LT  # noqa: E402

torch = LT.torch
P = LT.P
FLOOR_MIB = 2048
FREE_INTERVAL_S = 1.0
MAX_GAP_S = 3.0


def die(msg):
    """exit 2 with the reason on stderr"""
    print(msg, file=sys.stderr, flush=True)
    sys.exit(2)


def smi(args):
    return subprocess.run(["nvidia-smi"] + args, capture_output=True, text=True, timeout=15).stdout


def smi_query(uuid):
    """one sample: (free, used, total) MiB of the GPU and its compute processes [(pid, name, used MiB or None)]"""
    row = smi(["-i", uuid, "--query-gpu=memory.free,memory.used,memory.total", "--format=csv,noheader,nounits"]).strip().splitlines()[0]
    free, used, total = (int(x) for x in row.split(","))
    procs = []
    for line in smi(["--query-compute-apps=gpu_uuid,pid,process_name,used_memory", "--format=csv,noheader,nounits"]).splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) >= 4 and parts[0] == uuid:
            procs.append((int(parts[1]), ",".join(parts[2:-1]), int(parts[-1]) if parts[-1].isdigit() else None))
    return free, used, total, procs


def find_gpu(dev, tries=5):
    """this process's GPU uuid: its pid in the compute apps after CUDA starts; else the single CUDA_VISIBLE_DEVICES value"""
    torch.zeros(1, device=dev)
    torch.cuda.synchronize(dev)
    pid = str(os.getpid())
    for _ in range(tries):
        for line in smi(["--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"]).splitlines():
            parts = [x.strip() for x in line.split(",")]
            if len(parts) == 2 and parts[1] == pid:
                return {"uuid": parts[0], "found_by": "this pid in nvidia-smi --query-compute-apps"}
        time.sleep(1)
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if cvd and "," not in cvd:
        u = smi(["-i", cvd, "--query-gpu=uuid", "--format=csv,noheader"]).strip()
        if u.startswith("GPU-"):
            return {"uuid": u, "found_by": f"nvidia-smi -i CUDA_VISIBLE_DEVICES={cvd}"}
    die("the GPU of this process is not found in nvidia-smi; the free memory condition (design 15) cannot be checked")


class FreeSampler:
    """reads query() every interval s in a thread; mark() starts the step window; below() is True once a step-window sample is under the floor"""

    def __init__(self, query, interval=None, floor=FLOOR_MIB, own_pid=None):
        self.query, self.interval, self.floor = query, FREE_INTERVAL_S if interval is None else interval, floor
        self.own = os.getpid() if own_pid is None else own_pid
        self.samples, self.failures, self.procs, self.own_used = [], 0, {}, None
        self.mark_t = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._th = threading.Thread(target=self._loop, daemon=True)

    def _loop(self):
        while not self._stop.is_set():
            t0 = time.time()
            try:
                free, used, total, procs = self.query()
                with self._lock:
                    self.samples.append((time.time(), free, used, total))
                    for pid, name, mib in procs:
                        if pid == self.own:
                            self.own_used = max(self.own_used or 0, mib or 0)
                            continue
                        e = self.procs.setdefault(pid, {"pid": pid, "name": name, "max_used_mib": None})
                        if mib is not None:
                            e["max_used_mib"] = max(e["max_used_mib"] or 0, mib)
            except Exception:
                with self._lock:
                    self.failures += 1
            self._stop.wait(max(0.0, self.interval - (time.time() - t0)))

    def start(self):
        self._th.start()
        return self

    def stop(self):
        self._stop.set()
        self._th.join(timeout=30)

    def mark(self):
        if self.mark_t is None:
            self.mark_t = time.time()

    def _window(self):
        with self._lock:
            return [s for s in self.samples if self.mark_t is not None and s[0] >= self.mark_t]

    def below(self):
        return any(s[1] < self.floor for s in self._window())

    def record(self, end_t):
        w = self._window()
        with self._lock:
            allf = [s[1] for s in self.samples]
            procs = sorted(self.procs.values(), key=lambda e: e["pid"])
        ts = [self.mark_t] + [s[0] for s in w] + [end_t] if self.mark_t is not None else []
        gap = max((b - a for a, b in zip(ts, ts[1:])), default=None)
        return {"floor_mib": self.floor, "interval_s": self.interval, "max_gap_allowed_s": MAX_GAP_S,
                "min_free_mib_steps": min((s[1] for s in w), default=None), "samples_steps": len(w), "max_gap_s_steps": None if gap is None else round(gap, 2),
                "min_free_mib_bench": min(allf, default=None), "samples_bench": len(allf), "query_failures": self.failures,
                "used_mib_this_process_max": self.own_used, "total_mib": self.samples[-1][3] if self.samples else None, "other_processes": procs}


class BelowFloor(RuntimeError):
    pass


def bench_guarded(b, T, steps, dev, workers, query, bench=None):
    """lc6p_train.bench with the sampler around it and step_fn wrapped (mark the step window; stop when a step-window sample is below the floor)"""
    bench = bench or LT.bench
    smp = FreeSampler(query).start()
    orig = LT.step_fn

    def step(*a, **k):
        smp.mark()
        if smp.below():
            raise BelowFloor(f"GPU free below {FLOOR_MIB} MiB during the steps")
        return orig(*a, **k)
    LT.step_fn = step
    err = None
    try:
        r = bench(b, T, steps, dev, workers)
    except torch.cuda.OutOfMemoryError as e:
        err = {"error": "CUDA out of memory", "detail": str(e)[:200]}
    except BelowFloor as e:
        err = {"error": "free below the floor", "detail": str(e)}
    finally:
        LT.step_fn = orig
        end_t = time.time()
        smp.stop()
    if err is not None:
        r = {"batch": b, "clip": T, **err}
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    r["gpu_free"] = smp.record(end_t)
    return r


def fits(r, limit_hours):
    g = r.get("gpu_free") or {}
    mem = bool("error" not in r and r.get("peak_gib") is not None and r["peak_gib"] <= LT.MEM_MAX_GIB and r["projected_hours"] <= limit_hours)
    free_ok = bool(g.get("samples_steps") and g.get("min_free_mib_steps") is not None and g["min_free_mib_steps"] >= FLOOR_MIB
                   and g.get("max_gap_s_steps") is not None and g["max_gap_s_steps"] <= MAX_GAP_S)
    return mem and free_ok, {"peak_and_hours": mem, "free_floor": free_ok}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def main(argv=None, query_for=None, bench=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit_hours", type=float, default=24.0)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--guard_stopped", type=int, default=None, help="the tier whose bench Hardware's guard stopped (the partial file's started tier)")
    ap.add_argument("--guard_record", default=None, help="the guard's STOPPED_gpu<g> file that shows it")
    a = ap.parse_args(argv)
    out = Path(a.out)
    part = out.with_name(out.name + ".partial.json")
    if out.exists():
        raise SystemExit(f"{out} exists: never overwritten")
    if (a.guard_stopped is None) != (a.guard_record is None):
        die("--guard_stopped and --guard_record go together")
    dev = torch.device(a.device)
    rule = (f"first tier with no error, peak <= {LT.MEM_MAX_GIB} GiB, PT-A projected hours <= {a.limit_hours} (design 9) and the smallest nvidia-smi free of this GPU, "
            f"read every {FREE_INTERVAL_S:g} s during the bench's steps, >= {FLOOR_MIB} MiB with no gap over {MAX_GAP_S:g} s (design 15)")
    rec = json.load(open(part)) if part.exists() else {"rule": rule, "tiers": [], "started": None}
    if rec.get("rule") != rule:
        die(f"{part} was written with another rule (limit_hours?); remove it only after telling Lab")
    if rec["started"] is not None:
        k = rec["started"]["tier"]
        if a.guard_stopped != k:
            print(json.dumps({"stopped_inside_bench": rec["started"]}), flush=True)
            die(f"the bench of tier {k} started at {rec['started']['utc']} has no result (the process ended inside it). If Hardware's guard stopped "
                     f"it (guard/STOPPED_gpu<g>), start again with --guard_stopped {k} --guard_record <that file>; otherwise tell Lab")
        b, T = LT.TIERS[k - 1]
        rec["tiers"].append({"tier": k, "batch": b, "clip": T, "stopped_by_guard": True, "started_utc": rec["started"]["utc"],
                             "guard_record": str(Path(a.guard_record).resolve()), "guard_record_sha256": sha256(a.guard_record), "fits": False,
                             "fits_parts": {"peak_and_hours": None, "free_floor": False}})
        rec["started"] = None
        P.write_json(part, rec)
        print(json.dumps(rec["tiers"][-1]), flush=True)
    elif a.guard_stopped is not None:
        die(f"--guard_stopped {a.guard_stopped} given but no bench was left unfinished in {part}")
    if query_for is None:
        if dev.type != "cuda":
            die("the free memory condition (design 15) needs a GPU")
        gpu = find_gpu(dev)
        query = lambda: smi_query(gpu["uuid"])  # noqa: E731
    else:
        gpu, query = query_for(dev)
    rec["gpu"] = gpu
    done = {t["tier"] for t in rec["tiers"]}
    chosen = next(({"tier": t["tier"], "batch": t["batch"], "clip": t["clip"], "self_fed": t["clip"] - 6} for t in rec["tiers"] if t["fits"]), None)
    for k, (b, T) in enumerate(LT.TIERS, 1):
        if chosen is not None:
            break
        if k in done:
            continue
        rec["started"] = {"tier": k, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        P.write_json(part, rec)
        r = bench_guarded(b, T, a.steps, dev, a.workers, query, bench=bench)
        r["tier"] = k
        r["fits"], r["fits_parts"] = fits(r, a.limit_hours)
        rec["tiers"].append(r)
        rec["started"] = None
        P.write_json(part, rec)
        g = r["gpu_free"]
        print(json.dumps(r), flush=True)
        print(f"tier {k}: other processes on the GPU during the bench: " + (", ".join(f"pid {p['pid']} {p['name']} {p['max_used_mib']} MiB" for p in g["other_processes"])
                                                                          or "none") + f"; smallest free in the steps {g['min_free_mib_steps']} MiB", flush=True)
        if r["fits"]:
            chosen = {"tier": k, "batch": b, "clip": T, "self_fed": T - 6}
    rec["chosen"] = chosen
    rec.pop("started", None)
    P.write_json(out, rec)
    part.unlink()
    return 0 if chosen else 3


if __name__ == "__main__":
    sys.exit(main())
