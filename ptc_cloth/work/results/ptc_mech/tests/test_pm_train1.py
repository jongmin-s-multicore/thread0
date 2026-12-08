"""Test of the first training rows of the PT-C mechanism design (E5: pm_e5.py, run_pm_e5.sh; E3: pm_e3.py, run_pm_e3.sh; design
results/lab/design/20261208_ptc_mechanism/design.md 3.2, 7, 786b0fe2; Coder 2026-12-08). CPU, dino_wm env, the real B command log, slim, mid4 list, mid4 cache and
C's config. Outputs go to a temporary folder under runs/_test_tmp (run_test_clean.py removes it). No result value is read or printed.
  1 the passed files used are unchanged (cloth_mid2 SHA256SUMS_m2_train, cloth_mid4 SHA256SUMS_m4_stage1, ptc_split rs_models.py, lc6_patch stage0 / stage1);
    SHA256SUMS_pm_train1 holds the new files; both run scripts pass bash -n
  2 E5 slim: V-hist part 1 passes (only num_hist and model.num_hist differ, 1 -> 4; every other key the same object; NaN losses count as equal); the slim is
    never overwritten
  3 E5 cmd: V-hist part 2 passes (positionals 0 and 2 and --tag differ, --seeds 0); with --token_devices cpu that option may differ too and nothing else
  4 E5 windows: B's count equals B's log (3,800 episodes, 209,000 windows of 2 frames); E5's windows have 5 frames
  5 E5 params: B and E5 build and run one forward pass on the CPU; E5 predicts 4 frames; the counts differ by the position table (3 x 196 x 404)
  6 E5 list: predictor_multi.py --list_only with E5's command writes the list file; V-hist part 3 passes on it and fails on a list with one name changed
  7 E3 info: the shared tensors of E3 and C (seed 0) are equal and equal C mid4 seed 0's config.json value; E3 has the 394-wide input Linear
  8 E3 V-nop passes on a real mid4 batch
  9 E3 training: lc6p_train train through pm_e3.setup for 3 steps on 16 clips (CPU) writes config.json with arm E3, momentum_weight 0, the row, the loss and the
    added code sha256; every log record has loss == pos_loss; V-one-change against C mid4 seed 0 differs only in the allowed keys and the test-only ones
    (steps, ckpt_steps, max_clips, train_clips, val_clips); arm C still builds C's network in the same process
 10 run_pm_e3.sh and run_pm_e5.sh stop on another card (a stand-in python that reports another card)
usage: CUDA_VISIBLE_DEVICES= python3 results/lab/shared/coder/run_test_clean.py -- envs/dino_wm/bin/python results/ptc_mech/tests/test_pm_train1.py
"""
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PM = HERE.parent
ROOT = PM.parents[1]
PY = ROOT / "envs" / "dino_wm" / "bin" / "python"
REPO = ROOT / "thread0-clothsize"
base = Path(os.environ.get("TMPDIR") or tempfile.gettempdir())
TD = Path(tempfile.mkdtemp(prefix="pm_train1_", dir=base))
FAILS, N = [], [0]
ENV = dict(os.environ, CUDA_VISIBLE_DEVICES="", DINO_WORK=str(ROOT))


def check(name, ok, info=""):
    N[0] += 1
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f"  ({str(info)[-500:]})" if info and not ok else ""), flush=True)
    if not ok:
        FAILS.append(name)


def run(args, cwd=REPO, env=None):
    p = subprocess.run([str(PY)] + [str(x) for x in args], cwd=cwd, capture_output=True, text=True, env=env or ENV)
    return p.returncode, p.stdout + p.stderr


def load(p):
    return json.load(open(p))


def t1():
    for d, files in ((ROOT / "results/cloth_mid2", ["SHA256SUMS_m2_train"]), (ROOT / "results/cloth_mid4", ["SHA256SUMS_m4_stage1"]),
                     (ROOT / "results/lc6_patch", ["SHA256SUMS_stage0", "SHA256SUMS_stage1"]), (PM, ["SHA256SUMS_pm_train1"])):
        p = subprocess.run(["sha256sum", "-c"] + files, cwd=d, capture_output=True, text=True)
        check(f"1 {d.name} {' '.join(files)}", p.returncode == 0, p.stdout + p.stderr)
    line = [l for l in open(ROOT / "results/ptc_split/SHA256SUMS") if l.strip().endswith(" rs_models.py")]
    p = subprocess.run(["sha256sum", "-c", "-"], cwd=ROOT / "results/ptc_split", input="".join(line), capture_output=True, text=True)
    check("1 rs_models.py unchanged", len(line) == 1 and p.returncode == 0, p.stdout + p.stderr)
    names = {l.split()[1] for l in open(PM / "SHA256SUMS_pm_train1") if l.strip()}
    check("1 SHA256SUMS_pm_train1 files", names == {"pm_e5.py", "run_pm_e5.sh", "pm_e3.py", "run_pm_e3.sh", "tests/test_pm_train1.py", "README_pm_train1.md"}, names)
    for s in ("run_pm_e5.sh", "run_pm_e3.sh"):
        check(f"1 bash -n {s}", subprocess.run(["bash", "-n", str(PM / s)]).returncode == 0)


E5 = TD / "e5"


def t2():
    rc, out = run([PM / "pm_e5.py", "slim", "--out", E5])
    r = load(E5 / "slim_h4.json")
    check("2 slim: V-hist part 1", rc == 0 and r["passed"] and r["cfg_keys_differing"] == ["model.num_hist", "num_hist"], out)
    check("2 slim: lines changed", r["cfg_lines_changed"] == ["num_hist: 1 -> num_hist: 4", "  num_hist: 1 ->   num_hist: 4"], r["cfg_lines_changed"])
    rc, out = run([PM / "pm_e5.py", "slim", "--out", E5])
    check("2 slim: never overwritten", rc != 0 and "never overwritten" in out, out)


def t3():
    rc, out = run([PM / "pm_e5.py", "cmd", "--out", E5])
    r = load(E5 / "cmd.json")
    check("3 cmd: V-hist part 2", rc == 0 and r["V-hist part 2"]["passed"] and r["positionals_differing"] == [0, 2] and r["options_differing"] == ["--tag"], out)
    check("3 cmd: slim and out", r["argv"][2] == str((E5 / "cloth_sim_slim_h4.pt").resolve()) and r["argv"][4] == str(E5.resolve() / "out"), r["argv"][:5])
    e2 = TD / "e5_cpu"
    e2.mkdir()
    rc, out = run([PM / "pm_e5.py", "cmd", "--out", e2, "--token_devices", "cpu"])
    r2 = load(e2 / "cmd.json")
    check("3 cmd --token_devices cpu", rc == 0 and r2["options_differing"] == ["--tag", "--token_devices"] and r2["argv"][r2["argv"].index("--token_devices") + 1] == "cpu", out)


def t4():
    rc, out = run([PM / "pm_e5.py", "windows", "--out", E5 / "windows.json"])
    r = load(E5 / "windows.json")
    check("4 windows: B count = B log", rc == 0 and r["passed"] and r["episodes"] == 3800 and r["windows"]["B"] == 209000, out)
    check("4 windows: E5 window 5 frames", r["window_frames"] == {"B": 2, "E5": 5} and r["windows"]["E5"] == sum(max(T - 25 + 1, 0) for T in [64] * 3800)
          if r["lengths_seen"] == [64] else r["window_frames"] == {"B": 2, "E5": 5}, r["lengths_seen"])


def t5():
    rc, out = run([PM / "pm_e5.py", "params", "--slim", E5 / "cloth_sim_slim_h4.pt", "--out", E5 / "params.json"])
    r = load(E5 / "params.json")
    b, e = r["rows"]["B"], r["rows"]["E5"]
    check("5 params: forward ok", rc == 0 and r["passed"] and b["forward_ok"] and e["forward_ok"] and e["z_pred_frames"] == 4 and b["z_pred_frames"] == 1, out)
    check("5 params: difference = position table", e["params_total"] - b["params_total"] == 3 * 196 * 404, (b["params_total"], e["params_total"]))


def t6():
    argv = load(E5 / "cmd.json")["argv"]
    (E5 / "out").mkdir(exist_ok=True)
    rc, out = run(argv[1:] + ["--list_only"])
    sp = E5 / "out" / "train_cloth_sim_h1f5_mid4h4_split.json"
    check("6 list_only wrote the list", rc == 0 and sp.exists(), out)
    rc, out = run([PM / "pm_e5.py", "vlist", "--split", sp, "--out", E5 / "v_list.json"])
    check("6 V-hist part 3 passes", rc == 0 and load(E5 / "v_list.json")["passed"], out)
    bad = load(sp)
    bad["splits"]["a080_train"]["train"][0] = "episode_99999.mp4"
    (TD / "bad_split.json").write_text(json.dumps(bad))
    rc, out = run([PM / "pm_e5.py", "vlist", "--split", TD / "bad_split.json", "--out", TD / "v_list_bad.json"])
    check("6 V-hist part 3 fails on a changed list", rc == 3 and not load(TD / "v_list_bad.json")["passed"], out)


E3 = TD / "e3"


def t7():
    rc, out = run([PM / "pm_e3.py", "info", "--seed", "0", "--out", E3 / "info.json"])
    r = load(E3 / "info.json")
    c0 = load(ROOT / "train_runs/cloth_mid4/PTC_s0/config.json")
    check("7 info: shared equal", rc == 0 and r["shared_equal"] and r["E3"]["shared_tensors_sha256"] == c0["shared_tensors_sha256"], out)
    check("7 info: C parameters as C's config", r["C"]["parameters"] == c0["parameters"] and r["E3"]["input_linear"] == [394, 394], r)


def t8():
    rc, out = run([PM / "pm_e3.py", "vnop", "--out", E3 / "v_nop.json"])
    check("8 V-nop", rc == 0 and load(E3 / "v_nop.json")["passed"], out)


TRAIN = r'''
import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import pm_e3
P, LT, R = pm_e3.setup()
out = Path(sys.argv[2])
P.write_json(out / "mid4_inputs.json", pm_e3.MT.inputs_record())
rc = LT.main(pm_e3.train_argv(0, out) + ["--steps", "3", "--ckpt_steps", "3", "--device", "cpu", "--workers", "0", "--max_clips", "16", "--log_every", "1",
                                        "--val_every", "1000", "--save_every", "1000"])
c = LT.M.build("PT", "C", 0)
print(json.dumps({"rc": rc, "c_type": type(c).__name__, "c_arm": getattr(c, "arm", None), "c_pred": type(c.predictor).__name__}))
'''


def t9():
    run_dir = TD / "train" / "E3_s0"
    run_dir.mkdir(parents=True)
    (TD / "train.py").write_text(TRAIN)
    rc, out = run([TD / "train.py", PM, run_dir])
    last = [l for l in out.strip().split("\n") if l.startswith("{\"rc\"")]
    info = json.loads(last[-1]) if last else {}
    check("9 train ran", rc == 0 and info.get("rc") in (0, None) and (run_dir / "config.json").exists(), out)
    c = load(run_dir / "config.json")
    check("9 config: arm, momentum_weight, row, loss", c["arm"] == "E3" and c["momentum_weight"] == 0.0 and "row" in c and "q MSE only" in c["loss"], c.get("arm"))
    check("9 config: code sha256 added", {"rs_models.py", "m4_train.py", "pm_e3.py"} <= set(c["code_sha256"]), sorted(c["code_sha256"]))
    recs = [json.loads(l) for l in open(run_dir / "log.jsonl") if l.strip()]
    tr = [r for r in recs if "loss" in r and "pos_loss" in r]
    check("9 log: loss == pos_loss", tr and all(r["loss"] == r["pos_loss"] for r in tr) and all(math.isfinite(r["loss"]) for r in tr), tr[:1])
    rc, out = run([PM / "pm_e3.py", "vone", "--run", run_dir, "--out", E3 / "v_one.json"])
    v = load(E3 / "v_one.json")
    test_only = {"steps", "ckpt_steps", "max_clips", "train_clips", "val_clips"}
    check("9 V-one-change: only allowed and test-only keys", set(v["config_keys_not_allowed"]) <= test_only and v["shared_tensors_equal"] and v["seed_equal"]
          and not v["mid4_inputs_keys_not_allowed"], v)
    check("9 V-one-change: code files changed from C = none", v["code_files_changed_from_C"] == [], v["code_files_changed_from_C"])
    check("9 arm C still C's network", info.get("c_arm") == "C" and info.get("c_pred") != "QPredictor", info)


FAKE = '''#!/usr/bin/env bash
if [ "$1" = "-c" ]; then case "$2" in *get_device_name*) echo "NVIDIA GeForce RTX 3060"; exit 0 ;; esac; fi
exec __PY__ "$@"
'''


def t10():
    fake = TD / "fakepy"
    fake.write_text(FAKE.replace("__PY__", str(PY)))
    fake.chmod(0o755)
    w = TD / "w"
    for sub in ("results", "train_runs/cloth_mid4", "runs/cloth_mid4/stage1", "runs/lab"):
        (w / sub).mkdir(parents=True, exist_ok=True)
    for name in ("ptc_mech", "cloth_mid2", "cloth_mid4", "lc6_patch", "ptc_split"):
        os.symlink(ROOT / "results" / name, w / "results" / name)
    os.symlink(REPO, w / "thread0-clothsize")
    os.symlink(ROOT / "train_runs/cloth_mid4/PTC_s0", w / "train_runs/cloth_mid4/PTC_s0")
    (w / "runs/cloth_mid4/stage1/STAGE1_DONE").write_text("x\n")
    env = dict(ENV, DINO_WORK=str(w), PM_PY=str(fake))
    for script, args, marker in (("run_pm_e3.sh", ["0"], w / "runs/ptc_mech/e3_s0/E3_FAILED"), ("run_pm_e5.sh", [], w / "runs/ptc_mech/e5_train/E5_FAILED")):
        p = subprocess.run(["bash", str(PM / script)] + args, capture_output=True, text=True, env=env)
        msg = marker.read_text() if marker.exists() else ""
        check(f"10 {script} stops on another card", p.returncode != 0 and "training card must be" in msg, p.stdout[-400:] + p.stderr[-400:] + msg)
        check(f"10 {script} trained nothing", not (w / "train_runs/ptc_mech").exists() and not (w / "runs/ptc_mech/e5_train/out").exists())


try:
    E5.mkdir(parents=True)
    E3.mkdir(parents=True)
    for t in (t1, t2, t3, t4, t5, t6, t7, t8, t9, t10):
        try:
            t()
        except Exception as e:  # noqa: BLE001
            check(f"{t.__name__} raised", False, f"{type(e).__name__}: {e}")
finally:
    shutil.rmtree(TD, ignore_errors=True)
print(f"{N[0] - len(FAILS)}/{N[0]} passed" + (f"; FAILED: {FAILS}" if FAILS else ""))
sys.exit(1 if FAILS else 0)
