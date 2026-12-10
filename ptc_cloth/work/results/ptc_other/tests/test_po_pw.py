"""Test of the PhyWorld part of PT-C on other datasets (po_pw.py, run_po_pw.sh; design results/lab/design/20261208_ptc_other_datasets/design.md 3, 6, 12.2.3;
Coder 2026-12-08). CPU, small. The real parabola_eval.npz (groups) of this machine; made-up token files (a sparse full-size eval_tokens.npy), statistics,
configs and stage0 files. In the chain tests a fake python stands in for PW-patch's GPU steps (pw_tokens, pw_vread, pw_dino, pw_stage0, pw_stage0_v2,
pw_train bench / train, pw_eval_v2); po_pw.py and the shell helpers run on the real python. No result value is read.
  1 sha256: pw_patch SHA256SUMS_stage0, _stage0_v2, _stage1_v2, _stage1_v3, _stage3_v3 unchanged; SHA256SUMS_po_pw holds the new files; bash -n
  2 vtoken-pick: the 64 frames are ID videos 0-7 and fast videos 0-7 of make_report.groups at frames 0, 8, 16, 24, cells equal to the file's
  3 vtoken: equal samples pass (rel 0); 0.5 % noise passes; 2 % noise fails; other frames fail
  4 stats: host4's file put in place, the host's kept, sha256 = the reference config's; a wrong file fails and leaves the store as it was; a second call
    only checks
  5 vrecipe: seed / time / tokens / device differences pass; batch differs -> fail; stats sha256 differs -> fail; arm B -> fail
  6 vrepro: 0.01 passes, 0.03 fails, no summary fails
  7 chain: seeds 2 3 -> PO_PW_DONE, the checks passed, V-recipe per seed, EVAL_DONE per seed, the statistics swapped; seeds 0 / 1 refused; a missing input
    -> STOP_inputs and nothing trained
  8 chain: V-token fails -> STOP_vtoken, nothing trained
  9 chain: V-recipe fails -> the training is stopped (no TRAIN_DONE), STOP_vrecipe_s2; started again it stops without training
 10 chain: seed 2 non-finite twice -> run_status_s2.json diverged, PTC_s2_try1 kept, no eval of seed 2; seed 3 trained and evaluated
usage: CUDA_VISIBLE_DEVICES= systemd-run --user --scope -p MemoryMax=8G python3 results/lab/shared/coder/run_test_clean.py -- envs/dino_wm/bin/python \
         results/ptc_other/tests/test_po_pw.py
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PO = HERE.parent
ROOT = PO.parents[1]
PWC = ROOT / "results" / "pw_patch"
PY = ROOT / "envs" / "dino_wm" / "bin" / "python"
base = Path(os.environ.get("TMPDIR") or tempfile.gettempdir())
TD = Path(tempfile.mkdtemp(prefix="po_pw_", dir=base))
FAILS, N = [], [0]
ENV0 = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2", PW_ROOT=str(ROOT), PW_DATA=str(ROOT / "data_ssd" / "lewm_phyworld"))
sys.path.insert(0, str(PO))
sys.path.insert(0, str(PWC))


def check(name, ok, info=""):
    N[0] += 1
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f"  ({str(info)[-700:]})" if info and not ok else ""), flush=True)
    if not ok:
        FAILS.append(name)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def po(args, env):
    p = subprocess.run([str(PY), "-I", str(PO / "po_pw.py")] + [str(x) for x in args], capture_output=True, text=True, env=env)
    return p.returncode, p.stdout + p.stderr


def load(p):
    return json.load(open(p))


def make_store(store, seed=0):
    """a sparse full-size eval_tokens.npy with random cells at the sampled videos and frames"""
    os.environ["PW_DATA"] = ENV0["PW_DATA"]
    import po_pw
    import pw_common as P
    store.mkdir(parents=True, exist_ok=True)
    params = np.load(P.h5("eval").with_suffix(".npz"))["params"]
    vids = po_pw.sample_videos(params)
    mm = np.lib.format.open_memmap(store / "eval_tokens.npy", mode="w+", dtype=np.float16, shape=(len(params), 32, 196, 384))
    rng = np.random.default_rng(seed)
    for g in ("ID", "fast"):
        for v in vids[g]:
            for t in (0, 8, 16, 24):
                mm[v, t] = rng.standard_normal((196, 384)).astype(np.float16)
    mm.flush()
    del mm
    return vids, params


def t1():
    p = subprocess.run(["sha256sum", "-c", "SHA256SUMS_stage0", "SHA256SUMS_stage0_v2", "SHA256SUMS_stage1_v2", "SHA256SUMS_stage1_v3", "SHA256SUMS_stage3_v3"],
                       cwd=PWC, capture_output=True, text=True)
    check("1 pw_patch sha256", p.returncode == 0, p.stdout[-300:] + p.stderr)
    p = subprocess.run(["sha256sum", "-c", "SHA256SUMS_po_pw"], cwd=PO, capture_output=True, text=True)
    check("1 SHA256SUMS_po_pw", p.returncode == 0, p.stdout + p.stderr)
    names = {l.split()[1] for l in open(PO / "SHA256SUMS_po_pw") if l.strip()}
    check("1 SHA256SUMS_po_pw files", names == {"po_pw.py", "run_po_pw.sh", "tests/test_po_pw.py", "README_po_pw.md"}, names)
    check("1 bash -n run_po_pw.sh", subprocess.run(["bash", "-n", str(PO / "run_po_pw.sh")]).returncode == 0)


def t2_3():
    store = TD / "u" / "store"
    vids, params = make_store(store)
    import pw_common as P
    rc_, vc_ = P.phy()["MR"].groups(params)
    hand_id = [int(v) for v in np.where((rc_ == "id") & (vc_ == "id"))[0][:8]]
    hand_fast = [int(v) for v in np.where((rc_ == "id") & (vc_ == "fast"))[0][:8]]
    env = dict(ENV0, PW_STORE=str(store))
    rc, out = po(["vtoken-pick", "--out", TD / "u" / "a.npz", "--no_sha"], env)
    z = np.load(TD / "u" / "a.npz")
    tok = np.load(store / "eval_tokens.npy", mmap_mode="r")
    cells = all(np.array_equal(z["tokens"][i], tok[z["video"][i], z["frame"][i]]) for i in range(len(z["video"])))
    check("2 vtoken-pick", rc == 0 and z["tokens"].shape == (64, 196, 384) and z["tokens"].dtype == np.float16 and vids == {"ID": hand_id, "fast": hand_fast}
          and list(z["video"][:32:4]) == hand_id and list(z["video"][32::4]) == hand_fast and list(z["frame"][:4]) == [0, 8, 16, 24] and cells, out[-400:])
    a = dict(np.load(TD / "u" / "a.npz"))
    rng = np.random.default_rng(1)
    for name, scale, want in (("equal", 0.0, True), ("0.5 % noise", 0.005, True), ("2 % noise", 0.02, False)):
        b = dict(a)
        x = a["tokens"].astype(np.float32)
        b["tokens"] = (x + scale * np.linalg.norm(x.reshape(64, -1), axis=1)[:, None, None] / np.sqrt(196 * 384) * rng.standard_normal(x.shape)).astype(np.float16)
        np.savez(TD / "u" / "b.npz", **b)
        rc, out = po(["vtoken", "--host", TD / "u" / "a.npz", "--ref", TD / "u" / "b.npz", "--out", TD / "u" / "v.json"], env)
        v = load(TD / "u" / "v.json")
        check(f"3 vtoken {name}", v["passed"] is want and (rc == 0) is want and v["frames"] == 64 and (scale > 0 or v["rel_max"] == 0.0), v)
    b = dict(a)
    b["frame"] = a["frame"] + 1
    np.savez(TD / "u" / "b.npz", **b)
    rc, out = po(["vtoken", "--host", TD / "u" / "a.npz", "--ref", TD / "u" / "b.npz", "--out", TD / "u" / "v.json"], env)
    check("3 vtoken other frames", rc == 3 and load(TD / "u" / "v.json")["same_frames"] is False)


def stats_file(p, shift=0.0):
    rng = np.random.default_rng(3)
    np.savez(p, token_mean=rng.standard_normal(384) + shift, token_std=rng.random(384) + 0.5 + shift, mean_mean=rng.standard_normal(384), mean_std=rng.random(384) + 0.5)


def ref_config(p, stats_sha):
    c = {"kind": "PT", "arm": "C", "seed": 0, "batch": 4, "clip": 14, "self_fed": 8, "steps": 61170, "lr": 5e-05, "precision": "fp32",
         "tokens": {"source": "stored", "host": "remote", "stats": {"path": "/x/token_stats.npz", "sha256": stats_sha}, "file": {"path": "/x/train_tokens.npy", "sha256": "aa"}},
         "start_checks": {"cells_read": 3, "passed": True}, "parameters": 123, "shared_tensors_sha256": "s0", "code_sha256": {"pw_train.py": "c1"},
         "device": {"gpu": "NVIDIA GeForce RTX 3060"}, "started_utc": "2026-12-02T02:51:10Z"}
    Path(p).write_text(json.dumps(c))
    return c


def t4():
    d = TD / "s"
    store = d / "store"
    store.mkdir(parents=True)
    stats_file(store / "token_stats.npz", shift=0.001)
    stats_file(d / "host4.npz")
    stats_file(d / "wrong.npz", shift=0.5)
    host_sha = sha(store / "token_stats.npz")
    ref_config(d / "ref.json", sha(d / "host4.npz"))
    env = dict(ENV0, PW_STORE=str(store))
    rc, out = po(["stats", "--ref-stats", d / "wrong.npz", "--ref-config", d / "ref.json", "--out", d / "w.json"], env)
    check("4 stats: wrong file fails, store unchanged", rc == 3 and sha(store / "token_stats.npz") == host_sha and not (store / "token_stats_host.npz").exists(), out[-300:])
    rc, out = po(["stats", "--ref-stats", d / "host4.npz", "--ref-config", d / "ref.json", "--out", d / "s.json"], env)
    s = load(d / "s.json")
    check("4 stats: swapped", rc == 0 and sha(store / "token_stats.npz") == sha(d / "host4.npz") and sha(store / "token_stats_host.npz") == host_sha
          and s["token_stats_host_sha256"] == host_sha and 0 < s["host_vs_host4_rel_max"]["token_mean"] < 1, s)
    rc, out = po(["stats", "--ref-stats", d / "wrong.npz", "--ref-config", d / "ref.json", "--out", d / "s2.json"], env)
    check("4 stats: second call only checks", rc == 0 and sha(store / "token_stats.npz") == sha(d / "host4.npz"), out[-300:])


def t5():
    d = TD / "r"
    d.mkdir()
    ref = ref_config(d / "ref.json", "st")
    for name, change, want in (("allowed differences", {"seed": 2, "started_utc": "x", "shared_tensors_sha256": "s2", "device": {"gpu": "other"},
                                                         "tokens": dict(ref["tokens"], file={"path": "/y", "sha256": "bb"})}, True),
                               ("batch differs", {"seed": 2, "batch": 8}, False),
                               ("stats sha256 differs", {"seed": 2, "tokens": dict(ref["tokens"], stats={"path": "/x", "sha256": "other"})}, False),
                               ("arm B", {"seed": 2, "arm": "B"}, False)):
        run = d / name.replace(" ", "_")
        run.mkdir()
        (run / "config.json").write_text(json.dumps(dict(ref, **change)))
        rc, out = po(["vrecipe", "--run", run, "--ref-config", d / "ref.json", "--out", run / "v.json"], ENV0)
        v = load(run / "v.json")
        check(f"5 vrecipe {name}", v["passed"] is want and (rc == 0) is want, v)


def stage0(p, idv, fast, stop=False):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    Path(p).write_text(json.dumps({"stop": {"stop": stop}, "DINO-WM": {"60000": {"summary": {"ID": {"onestep": idv}, "fast": {"onestep": fast}}}}}))


def t6():
    d = TD / "p"
    stage0(d / "ref.json", 2.4875, 4.0009)
    for name, df, want in (("0.01", 0.01, True), ("0.03", 0.03, False)):
        stage0(d / "host.json", 2.4875 + df / 2, 4.0009 + df)
        rc, out = po(["vrepro", "--host", d / "host.json", "--ref", d / "ref.json", "--out", d / "v.json"], ENV0)
        v = load(d / "v.json")
        check(f"6 vrepro {name}", v["passed"] is want and (rc == 0) is want and abs(v["max_diff"] - df) < 1e-9, v)
    (d / "none.json").write_text("{}")
    rc, out = po(["vrepro", "--host", d / "none.json", "--ref", d / "ref.json", "--out", d / "v.json"], ENV0)
    check("6 vrepro no summary", rc == 3 and load(d / "v.json")["passed"] is False)


FAKE = r'''#!__PY__
import json, os, re, signal, sys, time
from pathlib import Path
REAL = "__PY__"
a = sys.argv[1:]
if len(a) >= 2 and a[0] == "-I" and Path(a[1]).name in ("pw_tokens.py", "pw_vread.py", "pw_dino.py", "pw_stage0.py", "pw_stage0_v2.py", "pw_train.py", "pw_eval_v2.py"):
    name, rest = Path(a[1]).name, a[2:]
    store, runs = Path(os.environ["PW_STORE"]), Path(os.environ["PW_RUNS"])
    log = open(runs / "calls.log", "a")
    def arg(k, d=None):
        return rest[rest.index(k) + 1] if k in rest else d
    if name == "pw_tokens.py":
        (store / "tokens.json").write_text("{}"); log.write("tokens\n")
    elif name == "pw_vread.py":
        (runs / "stage0").mkdir(parents=True, exist_ok=True)
        (runs / "stage0" / ("real_recon.npz" if arg("--part") == "decoder" else "probe_real.npz")).write_text("x")
    elif name == "pw_dino.py":
        log.write("dino\n")
    elif name == "pw_stage0.py":
        (runs / "stage0" / "stage0.json").write_text("{}")
    elif name == "pw_stage0_v2.py":
        (runs / "stage0" / "stage0_v2.json").write_text(json.dumps({"stop": {"stop": False}, "DINO-WM": {"60000": {"summary": {"ID": {"onestep": 2.4875}, "fast": {"onestep": 4.0009}}}}}))
    elif name == "pw_train.py" and rest[0] == "bench":
        Path(arg("--out")).write_text(json.dumps({"peak_gib": 9.0, "projected_hours": 9.0})); log.write("bench\n")
    elif name == "pw_train.py" and rest[0] == "train":
        out, seed = Path(arg("--out")), int(arg("--seed"))
        out.mkdir(parents=True, exist_ok=True)
        c = json.load(open(os.environ["PO_IN"] + "/PTC_s0_config.json"))
        import hashlib
        c.update(seed=seed, started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ"), batch=int(arg("--batch")) + int(os.environ.get("FAKE_BATCH_ADD", "0")))
        c["tokens"] = dict(c["tokens"], stats={"path": str(store / "token_stats.npz"), "sha256": hashlib.sha256((store / "token_stats.npz").read_bytes()).hexdigest()})
        (out / "config.json").write_text(json.dumps(c)); log.write(f"train {seed}\n"); log.flush()
        if str(seed) in os.environ.get("FAKE_NONFINITE", "").split(","):
            (out / "NONFINITE").write_text("non-finite loss at step 120\n"); sys.exit(2)
        time.sleep(float(os.environ.get("FAKE_TRAIN_SEC", "8")))
        (out / "TRAIN_DONE").write_text("x")
    elif name == "pw_eval_v2.py":
        log.write("eval " + Path(arg("--run")).name + "\n")
    sys.exit(0)
os.execv(REAL, [REAL] + a)
'''


def chain_space(name, perturb=False):
    w = TD / name
    store, runs, tr = w / "store", w / "runs", w / "train_runs"
    for p in (runs / "other" / "in", tr):
        p.mkdir(parents=True)
    make_store(store)
    stats_file(store / "token_stats.npz", shift=0.001)
    inn = runs / "other" / "in"
    stats_file(inn / "host4_token_stats.npz")
    ref_config(inn / "PTC_s0_config.json", sha(inn / "host4_token_stats.npz"))
    stage0(inn / "host4_stage0_v2.json", 2.4875, 4.0009 + 0.005)
    env = dict(ENV0, PW_STORE=str(store), PW_RUNS=str(runs), PW_TRAIN_RUNS=str(tr), PO_IN=str(inn))
    po(["vtoken-pick", "--out", inn / "host4_vtoken.npz", "--no_sha"], env)
    if perturb:
        z = dict(np.load(inn / "host4_vtoken.npz"))
        z["tokens"] = (z["tokens"].astype(np.float32) * 1.05).astype(np.float16)
        np.savez(inn / "host4_vtoken.npz", **z)
    fake = w / "fakepy"
    fake.write_text(FAKE.replace("__PY__", str(PY)))
    fake.chmod(0o755)
    env["PW_PY"] = str(fake)
    return w, env


def chain(env, *seeds, **extra):
    p = subprocess.run(["bash", str(PO / "run_po_pw.sh")] + [str(s) for s in seeds], capture_output=True, text=True, env=dict(env, **extra))
    return p.returncode, p.stdout + p.stderr


def calls(w):
    f = w / "runs" / "calls.log"
    return f.read_text().split("\n")[:-1] if f.exists() else []


def t7():
    w, env = chain_space("c_pass")
    rc, out = chain(env, 2, 3)
    o = w / "runs" / "other"
    ok = all(load(o / f)["passed"] for f in ("vtoken.json", "stats.json", "vrepro.json", "vrecipe_s2.json", "vrecipe_s3.json"))
    st = w / "store"
    check("7 chain seeds 2 3", rc == 0 and (o / "PO_PW_DONE").exists() and ok and (o / "EVAL_DONE_s2").exists() and (o / "EVAL_DONE_s3").exists()
          and sha(st / "token_stats.npz") == sha(o / "in" / "host4_token_stats.npz") and (st / "token_stats_host.npz").exists()
          and calls(w) == ["tokens", "dino", "bench", "train 2", "eval PTC_s2", "train 3", "eval PTC_s3"], (rc, calls(w), out[-600:]))
    rc, out = chain(env, 0)
    check("7 seed 0 refused", rc == 1 and "PW-patch" in out, out[-200:])
    w2, env2 = chain_space("c_inputs")
    (w2 / "runs" / "other" / "in" / "host4_stage0_v2.json").unlink()
    rc, out = chain(env2, 2)
    check("7 missing input stops", rc == 3 and (w2 / "runs" / "other" / "STOP_inputs").exists() and calls(w2) == [], (rc, out[-300:]))


def t8():
    w, env = chain_space("c_vtoken", perturb=True)
    rc, out = chain(env, 2)
    check("8 V-token fails", rc == 3 and (w / "runs" / "other" / "STOP_vtoken").exists() and not any(c.startswith("train") for c in calls(w)), (rc, calls(w), out[-300:]))


def t9():
    w, env = chain_space("c_vrecipe")
    rc, out = chain(env, 2, FAKE_BATCH_ADD="4", FAKE_TRAIN_SEC="20")
    o = w / "runs" / "other"
    run = w / "train_runs" / "PTC_s2"
    check("9 V-recipe fails: training stopped", rc == 3 and (o / "STOP_vrecipe_s2").exists() and not (run / "TRAIN_DONE").exists()
          and load(o / "vrecipe_s2.json")["not_allowed"] == ["batch"], (rc, calls(w), out[-400:]))
    rc, out = chain(env, 2)
    check("9 started again: stops without training", rc == 3 and calls(w).count("train 2") == 1, (rc, calls(w), out[-300:]))


def t10():
    w, env = chain_space("c_nonfinite")
    rc, out = chain(env, 2, 3, FAKE_NONFINITE="2")
    o = w / "runs" / "other"
    st = load(o / "run_status_s2.json") if (o / "run_status_s2.json").exists() else {}
    check("10 seed 2 diverged, seed 3 goes on", rc == 0 and [e["step"] for e in st.get("diverged", [])] == [120] and len(st.get("first_run_stopped", [])) == 1
          and (w / "train_runs" / "PTC_s2_try1").exists() and not (o / "EVAL_DONE_s2").exists() and (o / "EVAL_DONE_s3").exists()
          and "eval PTC_s2" not in calls(w) and (o / "vrecipe_s2_try1.json").exists(), (rc, st, calls(w), out[-500:]))


try:
    for t in (t1, t2_3, t4, t5, t6, t7, t8, t9, t10):
        try:
            t()
        except Exception as e:  # noqa: BLE001
            check(f"{t.__name__} raised", False, f"{type(e).__name__}: {e}")
finally:
    shutil.rmtree(TD, ignore_errors=True)
print(f"{N[0] - len(FAILS)}/{N[0]} passed" + (f"; FAILED: {FAILS}" if FAILS else ""))
sys.exit(1 if FAILS else 0)
