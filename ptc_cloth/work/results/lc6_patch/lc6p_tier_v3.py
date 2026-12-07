"""LC6-patch tier step, version 3: one process per tier and design 15's free-memory condition (design 15, Lab 2026-12-01; Engineer's criteria T1-T7, 05:54:40Z;
Coder 2026-12-01). dino_wm env. The passed lc6p_train.py (SHA256SUMS_stage1) is not changed: each tier's child process calls its bench unchanged.
Version 2 (lc6p_tier_v2.py, one process for all tiers) is replaced by this file and is not used.

Parent (this file, no CUDA in it): for tier k = start_tier .. 4 (lc6p_train.TIERS: batch 24, 12, 8 with clips of 13; batch 8 with clips of 10):
  - a thread reads this card's nvidia-smi memory.free (Engineer: memory.free = total - used - reserved; not total - used) and its compute processes once a second
    (FREE_INTERVAL_S), from before the child starts until after it has ended; every sample (UTC, MiB) is kept in the tier file (T3).
  - the child (`lc6p_tier_v3.py bench1`, its own process group) runs lc6p_train.bench (PT-A, 100 steps per phase) and writes a json: the bench result, the time of
    its first training step and of the bench's end (the step window: the real phase and the one-batch phase), and the uuid of its GPU (its pid in nvidia-smi).
    A CUDA OOM in the child is written as error "oom". A child that ends without its json (killed from outside, a crash, a timeout) is error "child ended" with
    its return code; the tier is not fitting and the next tier is benched (T2).
  - fits (design 9 + 15, T4) = no error, torch peak <= 22 GiB, PT-A projected hours <= limit (24), and the smallest memory.free of the samples in the step window
    >= 2,048 MiB, with at least one sample there and no gap of more than MAX_GAP_S s between samples (Coder: a missed second could hide a dip; T7 (c): no record ->
    not fitting). Every tier has its reasons: oom, error, mem, hours, free, free_record.
  - other processes on the card (T5): every compute process other than the child, with its largest MiB over the tier, plus a snapshot at the start and at the end.
  - not judged (Lab 2026-12-01, via Hardware): a tier that does not fit while another process used the card is "not judged"; nothing is chosen, the record goes
    to <out>.not_judged_<UTC>.json, exit 4, and the tier step is started again after that work ends. A child killed with no other process on the card is not fitting.
  - the tier file keeps every sample (epoch s, memory.free MiB, used MiB), the step window's start and end and the child's window, so the minimum can be recomputed.
  - the first fitting tier is chosen and the remaining tiers are not benched (T2: "첫 맞는 tier"); --all_tiers benches every tier from start_tier and still chooses
    the lowest-numbered fitting tier (the same tier). none -> exit 3. The file has the same "chosen" as version 1, so lc6p_train.py combine and lc6p_check_plan.py read it.
  - --start_tier k (default 1) benches from tier k only (Engineer W3); --earlier FILE records which earlier tier file showed the tiers below k not fitting (path, sha256).
  - the card: the single CUDA_VISIBLE_DEVICES value given to nvidia-smi -i (Hardware sets CUDA_DEVICE_ORDER=PCI_BUS_ID); each child's own uuid must be the same,
    else exit 2 (the free values would be of another card).
usage (cwd thread0-clothsize, env sourced, CUDA_VISIBLE_DEVICES=<one card>):
  python results/lc6_patch/lc6p_tier_v3.py --out tier_seed0.json [--limit_hours 24] [--steps 100] [--workers 6] [--start_tier 1 [--earlier FILE]] [--all_tiers]
  python results/lc6_patch/lc6p_tier_v3.py bench1 --batch 24 --clip 13 --out tier1_bench.json    (the child; the parent calls it)
"""
import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))
import lc6p_train as LT  # noqa: E402  (torch is imported; the parent never touches CUDA)

P = LT.P
FLOOR_MIB = 2048
FREE_INTERVAL_S = 1.0
MAX_GAP_S = 3.0
CHILD_TIMEOUT_S = 4 * 3600


def utc(t=None):
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() if t is None else t))


def die(msg):
    print(msg, file=sys.stderr, flush=True)
    sys.exit(2)


def smi(args):
    return subprocess.run(["nvidia-smi"] + args, capture_output=True, text=True, timeout=15).stdout


def smi_query(uuid):
    """one sample: memory.free, used, total (MiB) of the card and its compute processes [(pid, name, used MiB or None)]"""
    row = smi(["-i", uuid, "--query-gpu=memory.free,memory.used,memory.total", "--format=csv,noheader,nounits"]).strip().splitlines()[0]
    free, used, total = (int(x) for x in row.split(","))
    procs = []
    for line in smi(["--query-compute-apps=gpu_uuid,pid,process_name,used_memory", "--format=csv,noheader,nounits"]).splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) >= 4 and parts[0] == uuid:
            procs.append((int(parts[1]), ",".join(parts[2:-1]), int(parts[-1]) if parts[-1].isdigit() else None))
    return free, used, total, procs


def card_uuid():
    """the parent's card: the single CUDA_VISIBLE_DEVICES value through nvidia-smi -i"""
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not cvd or "," in cvd:
        die(f"CUDA_VISIBLE_DEVICES must name one card (it is '{cvd}')")
    u = smi(["-i", cvd, "--query-gpu=uuid", "--format=csv,noheader"]).strip()
    if not u.startswith("GPU-"):
        die(f"nvidia-smi -i {cvd} gives no uuid")
    return {"uuid": u, "cuda_visible_devices": cvd, "cuda_device_order": os.environ.get("CUDA_DEVICE_ORDER")}


class Sampler:
    """query() every interval s in a thread; samples (t, free, used, total); the largest MiB of every pid seen; the processes at the first and the last sample"""

    def __init__(self, query, interval=None):
        self.query, self.interval = query, FREE_INTERVAL_S if interval is None else interval
        self.samples, self.failures, self.procs, self.first_procs, self.last_procs = [], 0, {}, None, None
        self._stop, self._lock = threading.Event(), threading.Lock()
        self._th = threading.Thread(target=self._loop, daemon=True)

    def _loop(self):
        while not self._stop.is_set():
            t0 = time.time()
            try:
                free, used, total, procs = self.query()
                with self._lock:
                    self.samples.append((time.time(), free, used, total))
                    snap = [{"pid": p, "name": n, "used_mib": m} for p, n, m in procs]
                    self.first_procs = snap if self.first_procs is None else self.first_procs
                    self.last_procs = snap
                    for p, n, m in procs:
                        e = self.procs.setdefault(p, {"pid": p, "name": n, "max_used_mib": None})
                        if m is not None:
                            e["max_used_mib"] = max(e["max_used_mib"] or 0, m)
            except Exception:
                with self._lock:
                    self.failures += 1
            self._stop.wait(max(0.0, self.interval - (time.time() - t0)))

    def start(self):
        self._th.start()
        return self

    def stop(self):
        self._stop.set()
        self._th.join(timeout=60)


def child_main(argv, bench=None, own_uuid=None):
    """bench1: lc6p_train.bench in this process with step_fn wrapped (the first step's time); writes the json; OOM -> error "oom" (exit 0)"""
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--batch", type=int, required=True)
    ap.add_argument("--clip", type=int, required=True, choices=(13, 10))
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    torch = LT.torch
    dev = torch.device(a.device)
    rec = {"pid": os.getpid(), "batch": a.batch, "clip": a.clip}
    if own_uuid is None and dev.type == "cuda":
        torch.zeros(1, device=dev)
        torch.cuda.synchronize(dev)
        own_uuid = find_own_uuid()
    rec["child_uuid"] = own_uuid
    mark = {}
    orig = LT.step_fn

    def step(*x, **k):
        mark.setdefault("first_step_t", time.time())
        return orig(*x, **k)
    LT.step_fn = step
    try:
        rec["bench"] = (bench or LT.bench)(a.batch, a.clip, a.steps, dev, a.workers)
    except torch.cuda.OutOfMemoryError as e:
        rec["error"], rec["detail"] = "oom", str(e)[:300]
    finally:
        LT.step_fn = orig
        rec["end_t"] = time.time()
    rec["first_step_t"] = mark.get("first_step_t")
    P.write_json(a.out, rec)
    return 0


def find_own_uuid(tries=5):
    pid = str(os.getpid())
    for _ in range(tries):
        for line in smi(["--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"]).splitlines():
            parts = [x.strip() for x in line.split(",")]
            if len(parts) == 2 and parts[1] == pid:
                return parts[0]
        time.sleep(1)
    return None


def judge(child, samples, limit_hours, t_start, t_end):
    """the tier's record from the child's json (None if it ended without one) and the samples; reasons and fits (T4)"""
    reasons, r = [], {}
    if child is None:
        reasons.append("error")
    elif child.get("error") == "oom":
        reasons.append("oom")
        r.update(error="oom", detail=child.get("detail"))
    else:
        b = child["bench"]
        r.update({k: b.get(k) for k in ("peak_gib", "real_step_s", "cached_step_s", "loader_batch_s", "projected_hours", "finite", "steps", "workers", "device")})
        if b.get("peak_gib") is None or b["peak_gib"] > LT.MEM_MAX_GIB:
            reasons.append("mem")
        if b.get("projected_hours") is None or b["projected_hours"] > limit_hours:
            reasons.append("hours")
    w0 = child.get("first_step_t") if child else None
    w1 = child.get("end_t") if child else None
    win = [s for s in samples if w0 is not None and w1 is not None and w0 <= s[0] <= w1]
    ts = ([w0] + [s[0] for s in win] + [w1]) if w0 is not None and w1 is not None else []
    gap = max((y - x for x, y in zip(ts, ts[1:])), default=None)
    free = {"floor_mib": FLOOR_MIB, "interval_s": FREE_INTERVAL_S, "max_gap_allowed_s": MAX_GAP_S, "formula": "nvidia-smi memory.free (= total - used - reserved)",
            "step_window_t": [round(w0, 3), round(w1, 3)] if w0 is not None and w1 is not None else None,
            "step_window_utc": [utc(w0), utc(w1)] if w0 is not None and w1 is not None else None,
            "min_free_mib_steps": min((s[1] for s in win), default=None), "samples_steps": len(win), "max_gap_s_steps": None if gap is None else round(gap, 2),
            "min_free_mib_tier": min((s[1] for s in samples), default=None), "samples_tier": len(samples),
            "child_window_t": [round(t_start, 3), round(t_end, 3)], "child_window_utc": [utc(t_start), utc(t_end)]}
    if not win or gap is None or gap > MAX_GAP_S:
        reasons.append("free_record")
    elif free["min_free_mib_steps"] < FLOOR_MIB:
        reasons.append("free")
    r["gpu_free"] = free
    r["fits"], r["reasons"] = not reasons, reasons
    return r


def run_tier(k, b, T, a, gpu, query, child_cmd):
    tmp = Path(a.out).with_name(Path(a.out).name + f".tier{k}.child.json")
    if tmp.exists():
        tmp.unlink()
    smp = Sampler(query).start()
    time.sleep(min(2.0, 2 * smp.interval))     # samples before the child starts
    t_start = time.time()
    cmd = child_cmd(b, T, a, tmp)
    proc = subprocess.Popen(cmd, start_new_session=True)
    RUNNING[0] = proc
    try:
        rc = proc.wait(timeout=a.child_timeout)
        timed_out = False
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        rc, timed_out = proc.wait(), True
    RUNNING[0] = None
    t_end = time.time()
    time.sleep(min(2.0, 2 * smp.interval))     # samples after it has ended
    smp.stop()
    child = json.load(open(tmp)) if tmp.exists() and rc == 0 else None
    if child is not None and child.get("child_uuid") != gpu["uuid"]:
        die(f"tier {k}: the child's GPU {child.get('child_uuid')} is not the card {gpu['uuid']} (CUDA_DEVICE_ORDER?): stop, nothing written")
    r = {"tier": k, "batch": b, "clip": T, "self_fed": T - 6, "child_returncode": rc, "child_timed_out": timed_out}
    r.update(judge(child, smp.samples, a.limit_hours, t_start, t_end))
    if child is None:
        r["error"] = "child ended" + (" (timeout)" if timed_out else "") + f", return code {rc}"
    r["gpu_free"].update(query_failures=smp.failures, child_pid=proc.pid,
                         other_processes=sorted((e for p, e in smp.procs.items() if p != proc.pid), key=lambda e: e["pid"]),
                         processes_at_start=smp.first_procs, processes_at_end=smp.last_procs,
                         samples_fields=["epoch_s", "free_mib", "used_mib"], samples=[[round(t, 3), f, u] for t, f, u, _ in smp.samples])
    if tmp.exists():
        tmp.unlink()
    return r


RUNNING = [None]


def on_term(signum, frame):
    p = RUNNING[0]
    if p is not None and p.poll() is None:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except OSError:
            pass
    sys.exit(128 + signum)


def default_child_cmd(b, T, a, out):
    return [sys.executable, str(HERE), "bench1", "--batch", str(b), "--clip", str(T), "--steps", str(a.steps), "--workers", str(a.workers),
            "--device", a.device, "--out", str(out)]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def main(argv=None, gpu_query=None, child_cmd=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["bench1"]:
        return child_main(argv[1:])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit_hours", type=float, default=24.0)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--start_tier", type=int, default=1, choices=range(1, len(LT.TIERS) + 1))
    ap.add_argument("--earlier", default=None, help="the earlier tier file that showed the tiers below --start_tier not fitting")
    ap.add_argument("--all_tiers", action="store_true", help="bench every tier from start_tier; the chosen tier is still the lowest-numbered fitting one")
    ap.add_argument("--child_timeout", type=float, default=CHILD_TIMEOUT_S)
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists: never overwritten")
    out.parent.mkdir(parents=True, exist_ok=True)
    if (a.start_tier > 1) != (a.earlier is not None):
        die("--start_tier above 1 needs --earlier (the file that showed the lower tiers not fitting), and --earlier needs --start_tier above 1")
    gpu, query = gpu_query() if gpu_query else (lambda g: (g, lambda: smi_query(g["uuid"])))(card_uuid())
    signal.signal(signal.SIGTERM, on_term)
    rule = (f"one child process per tier; fits = no error, torch peak <= {LT.MEM_MAX_GIB} GiB, PT-A projected hours <= {a.limit_hours} (design 9) and the smallest "
            f"nvidia-smi memory.free of the card in the bench's steps (read every {FREE_INTERVAL_S:g} s, no gap over {MAX_GAP_S:g} s) >= {FLOOR_MIB} MiB (design 15); "
            "the lowest-numbered fitting tier is chosen" + (" (every tier benched)" if a.all_tiers else " (the remaining tiers are not benched)"))
    rec = {"rule": rule, "gpu": gpu, "start_tier": a.start_tier, "all_tiers": a.all_tiers, "started_utc": utc(), "tiers": []}
    if a.earlier:
        rec["earlier"] = {"path": str(Path(a.earlier).resolve()), "sha256": sha256(a.earlier)}
    chosen = None
    for k, (b, T) in enumerate(LT.TIERS, 1):
        if k < a.start_tier:
            continue
        print(f"tier {k} (batch {b}, clip {T}) start {utc()}", flush=True)
        r = run_tier(k, b, T, a, gpu, query, child_cmd or default_child_cmd)
        rec["tiers"].append(r)
        g = r["gpu_free"]
        print(json.dumps({x: y for x, y in r.items() if x != "gpu_free"} | {"min_free_mib_steps": g["min_free_mib_steps"], "samples_steps": g["samples_steps"]}), flush=True)
        print(f"tier {k}: other processes on the card: " + (", ".join(f"pid {p['pid']} {p['name']} {p['max_used_mib']} MiB" for p in g["other_processes"]) or "none"),
              flush=True)
        if not r["fits"] and g["other_processes"]:
            # Lab 2026-12-01 (via Hardware): a tier that does not fit while another process used the card is not judged; nothing is chosen, exit 4, and the
            # tier step is started again after that work has ended (from tier 1, or --start_tier k with --earlier this file)
            r["status"] = "not judged: another process on the card"
            rec["chosen"], rec["ended_utc"] = None, utc()
            nj = out.with_name(out.name + f".not_judged_{utc().replace(':', '')}.json")
            P.write_json(nj, rec)
            print(f"tier {k} is not judged (another process on the card): no tier file; record {nj}; start the tier step again after that work ends", flush=True)
            return 4
        if r["fits"] and chosen is None:
            chosen = {"tier": k, "batch": b, "clip": T, "self_fed": T - 6}
            if not a.all_tiers:
                break
    rec["chosen"] = chosen
    rec["ended_utc"] = utc()
    P.write_json(out, rec)
    print(json.dumps({"chosen": chosen}), flush=True)
    return 0 if chosen else 3


if __name__ == "__main__":
    sys.exit(main())
