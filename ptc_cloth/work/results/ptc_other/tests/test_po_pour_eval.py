"""Test of the Pour Water evaluation (po_pour_eval.py, run_po_pour_eval.sh; design 16.3, 16.5, 17, 19; Coder 2 2026-12-08). CPU, two episodes per split
(ind_test 0-1; ood_test 0-1 = one low, one high by W0). Outputs in a temporary folder (made-up pour statistics of zeros and ones; a made-up PT-C run with the
initial weights of seed 0). No result value is printed.
  1 SHA256SUMS_po_pour_eval holds the new files; SHA256SUMS_po_pour and the Push Sand sums unchanged; bash -n
  2 eval DINOWM: episodes/<g> and w0/<g> for ind (2), low (1), high (1) with w0 on the right side of 4000; px/<band|full>/<real|encdec|roll|one>/<g> (n, 60), roll
    and one NaN at steps 0-3 and finite at 4-59; z1/<g> NaN at 0-3, z1/copy/<g> NaN at 0; meta with the checkpoint (model_6) and the October code's sha256;
    px/band/real and px/full/real of ind episode 0 = an independent count (cv2 HSV mask written here from the definition, the band x 87-193, y 140-187)
  3 eval PTC on the made-up run: the same keys and shapes plus px/<band|full>/vdecode/<g>; label PTC_pour_s0_e30; V-decode: with statistics 0 / 1 the vdecode
    counts = the counts of the baseline decoder on the float16 encode_obs tokens of the same frames (an independent script)
  4 vrepro (two episodes per split): vrepro.json with here / stored for ind, low, high, rel_diff_model, passed; stored = h1f5_ep6.json's m3_fill model_px
  5 run_po_pour_eval.sh with a fake python for po_pour_eval.py: V-repro passed -> DINOWM and the five PT-C checkpoints, POUR_EVAL_DONE; V-repro not passed ->
    STOP_vrepro, nothing evaluated; no TRAIN_DONE -> STOP_train after DINOWM; a first stop trained again (run_status with an empty "diverged") is evaluated;
    a diverged seed -> POUR_EVAL_DIVERGED_s0, only DINOWM
usage: CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
         envs/dino_wm/bin/python -I results/ptc_other/tests/test_po_pour_eval.py
"""
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PO = HERE.parent
ROOT = PO.parents[1]
PY = ROOT / "envs" / "dino_wm" / "bin" / "python"
REPO = ROOT / "thread0-clothsize"
OCT = ROOT / "results" / "pour_water" / "h1f5_ep6.json"
base = Path(os.environ.get("TMPDIR") or tempfile.gettempdir())
TD = Path(tempfile.mkdtemp(prefix="po_pour_eval_", dir=base))
STORE, RUNS = TD / "store", TD / "runs"
FAILS, N = [], [0]
GROUPS = {"ind": 2, "low": 1, "high": 1}


def check(name, ok, info=""):
    N[0] += 1
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f"  ({str(info)[-500:]})" if info and not ok else ""), flush=True)
    if not ok:
        FAILS.append(name)


def sourced_env():
    p = subprocess.run(["bash", "-c", "source repro/env.sh >/dev/null 2>&1; env -0"], cwd=REPO, capture_output=True)
    env = dict(kv.split("=", 1) for kv in p.stdout.decode().split("\0") if "=" in kv)
    env.update(CUDA_VISIBLE_DEVICES="", DINO_WORK=str(ROOT), PO_ROOT=str(ROOT), OMP_NUM_THREADS="4", PO_POUR_STORE=str(STORE), PO_RUNS=str(RUNS),
               PO_POUR_STARTS="240")
    return env


ENV = sourced_env()


def run(args, code=None, env=None):
    cmd = [str(PY)] + (["-c", code] if code else []) + [str(x) for x in args]
    return subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, env=env or ENV)


def t1():
    p = subprocess.run(["sha256sum", "-c", "SHA256SUMS_po_pour_eval", "SHA256SUMS_po_pour", "SHA256SUMS_po_sand", "SHA256SUMS_po_sand_v2", "SHA256SUMS_po_sand_eval"],
                       cwd=PO, capture_output=True, text=True)
    check("1 sha256 of the eval set, po_pour and the passed Push Sand sets", p.returncode == 0, p.stdout + p.stderr)
    names = {l.split()[1] for l in open(PO / "SHA256SUMS_po_pour_eval") if l.strip()}
    check("1 SHA256SUMS_po_pour_eval files", names == {"po_pour_eval.py", "run_po_pour_eval.sh", "tests/test_po_pour_eval.py", "README_po_pour_eval.md"}, names)
    check("1 bash -n", subprocess.run(["bash", "-n", str(PO / "run_po_pour_eval.sh")]).returncode == 0)


def keys_ok(f, ptc=False):
    z = np.load(f)
    kinds = ("real", "encdec", "roll", "one") + (("vdecode",) if ptc else ())
    ok = all(z[f"px/{m}/{k}/{g}"].shape == (n, 60) for m in ("band", "full") for k in kinds for g, n in GROUPS.items())
    ok &= all(np.isnan(z[f"px/{m}/{k}/{g}"][:, :4]).all() and np.isfinite(z[f"px/{m}/{k}/{g}"][:, 4:]).all() for m in ("band", "full") for k in ("roll", "one")
              for g in GROUPS)
    ok &= all(np.isfinite(z[f"px/{m}/{k}/{g}"]).all() for m in ("band", "full") for k in kinds if k not in ("roll", "one") for g in GROUPS)
    ok &= all(z[f"z1/{g}"].shape == (n, 60) and np.isnan(z[f"z1/{g}"][:, :4]).all() and np.isfinite(z[f"z1/{g}"][:, 4:]).all()
              and np.isnan(z[f"z1/copy/{g}"][:, 0]).all() and np.isfinite(z[f"z1/copy/{g}"][:, 1:]).all() and len(z[f"episodes/{g}"]) == n for g, n in GROUPS.items())
    ok &= bool((z["w0/low"] < 4000).all() and (z["w0/high"] >= 4000).all())
    m = json.loads(str(z["meta"]))
    return bool(ok and "checkpoint" in m and "baseline" in m and m["baseline"]["path"].endswith("model_6.pth") and "eval_pour_water.py" in m["october_code"]), m, z


OWN = r'''
import sys, json, numpy as np, cv2, torch
sys.path.insert(0, ".")
from datasets.acwm_pour_water_dset import load_acwm_pour_water_split
from datasets.img_transforms import default_transform
d = load_acwm_pour_water_split(default_transform(224), sys.argv[1], "ind_test", exclude=list(range(60, 80)), normalize_action=True)
vis = d.get_frames(0, list(range(0, 300, 5)))[0]["visual"]
u8 = ((vis.clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).numpy()
band, full = [], []
for f in u8:
    h = cv2.cvtColor(f, cv2.COLOR_RGB2HSV)
    m = (h[..., 0] >= 98) & (h[..., 0] <= 110) & (h[..., 1] > 70) & (h[..., 2] > 100)
    band.append(int(m[140:187, 87:193].sum())); full.append(int(m.sum()))
np.save(sys.argv[2], np.array([band, full], np.float64))
'''

VDEC = r'''
import sys, json, numpy as np, cv2, torch
sys.path.insert(0, ".")
from omegaconf import OmegaConf
from plan import load_model
from datasets.acwm_pour_water_dset import load_acwm_pour_water_split
from datasets.img_transforms import default_transform
from pathlib import Path
b = Path(sys.argv[1]); cfg = OmegaConf.load(b / "hydra.yaml")
m = load_model(b / "checkpoints" / "model_6.pth", cfg, cfg.num_action_repeat, "cpu"); m.eval()
d = load_acwm_pour_water_split(default_transform(224), sys.argv[2], "ind_test", exclude=list(range(60, 80)), normalize_action=True)
band = []
with torch.no_grad():
    # ind_test episodes 0 and 1 (the eval's batch of 2), 120 frames decoded 64 at a time as the eval does, so the decoder sees the same batches
    z = torch.cat([m.encode_obs({"visual": d.get_frames(e, list(range(0, 300, 5)))[0]["visual"][None], "proprio": torch.zeros(1, 60, 1)})["visual"][0]
                   for e in (0, 1)]).half().float()
    for s in range(0, 120, 64):
        img = m.decode_obs({"visual": z[s:s + 64][:, None], "proprio": torch.zeros(len(z[s:s + 64]), 1, 10)})[0]["visual"][:, 0]
        for f in ((img.clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).numpy():
            h = cv2.cvtColor(f, cv2.COLOR_RGB2HSV)
            mk = (h[..., 0] >= 98) & (h[..., 0] <= 110) & (h[..., 1] > 70) & (h[..., 2] > 100)
            band.append(int(mk[140:187, 87:193].sum()))
np.save(sys.argv[3], np.array(band[:60], np.float64))
'''

MAKE = r'''
import json, sys, torch
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import po_pour_train as PT
PT.swap()
import lc6p_train as TR
run = Path(sys.argv[2]); run.mkdir(parents=True)
m = TR.M.build("PT", "C", 0)
torch.save(m.state_dict(), run / "weights_step61170.pt")
(run / "config.json").write_text(json.dumps({"kind": "PT", "arm": "C", "seed": 0}))
print("RESULT ok")
'''

DATA = "$DATA/data/acwm_phys/particle/pour_water"
BASE = ROOT / "train_runs" / "outputs" / "train_pw_h1f5"
EV = ["--device", "cpu", "--eps", 2, "--bs", 2, "--threads", 4]


def t2_4():
    STORE.mkdir(parents=True)
    np.savez(STORE / "token_stats.npz", token_mean=np.zeros(384), token_std=np.ones(384), mean_mean=np.zeros(384), mean_std=np.ones(384))
    f = RUNS / "pour" / "eval" / "DINOWM_pour.npz"
    p = run([PO / "po_pour_eval.py", "eval", "--row", "DINOWM"] + EV)
    ok, m, z = keys_ok(f) if f.exists() else (False, {}, None)
    check("2 eval DINOWM: keys, shapes, NaN layout, groups by W0, meta", p.returncode == 0 and ok, p.stderr[-500:])
    if z is not None:
        q = run([DATA, TD / "own.npy"], OWN)
        own = np.load(TD / "own.npy") if q.returncode == 0 else None
        check("2 real counts = an independent count (band, full) of ind episode 0", own is not None and np.array_equal(z["px/band/real/ind"][0], own[0])
              and np.array_equal(z["px/full/real/ind"][0], own[1]), q.stderr[-300:])
    run_dir = TD / "ptc_run"
    p = run([PO, run_dir], MAKE)
    check("3 made-up PT-C run", p.returncode == 0, p.stderr[-300:])
    p = run([PO / "po_pour_eval.py", "eval", "--row", "PTC", "--run", run_dir, "--step", 61170] + EV)
    f = RUNS / "pour" / "eval" / "PTC_pour_s0_e30.npz"
    ok, m, z = keys_ok(f, ptc=True) if f.exists() else (False, {}, None)
    check("3 eval PTC: keys, shapes, label", p.returncode == 0 and ok and m.get("label") == "PTC_pour_s0_e30", p.stderr[-500:])
    if z is not None:
        q = run([BASE, DATA, TD / "vdec.npy"], VDEC)
        ok = q.returncode == 0 and np.array_equal(z["px/band/vdecode/ind"][0], np.load(TD / "vdec.npy"))
        check("3 V-decode: vdecode = the decoder on float16 encode_obs tokens (statistics 0 / 1)", ok, q.stderr[-300:])
    p = run([PO / "po_pour_eval.py", "vrepro"] + EV)
    f = RUNS / "pour" / "vrepro.json"
    j = json.load(open(f)) if f.exists() else {}
    oc = json.load(open(OCT))["sets"]
    st_ok = j and all(j["stored"][g]["model"] == oc[sp]["m3_fill"][gg]["model_px"][0]
                      for g, (sp, gg) in {"ind": ("ind_test", "all"), "low": ("ood_test", "low"), "high": ("ood_test", "high")}.items())
    check("4 vrepro: the record", p.returncode in (0, 3) and set(j.get("here", {})) == {"ind", "low", "high"} and set(j.get("rel_diff_model", {})) == {"ind", "low", "high"}
          and "passed" in j and bool(st_ok) and [j["here"][g]["n"] for g in ("ind", "low", "high")] == [2, 1, 1], p.stderr[-300:])


FAKE = r'''#!/bin/bash
if [ "${1##*/}" = po_pour_eval.py ]; then
  cmd=$2; shift 2; declare -A A; while [ $# -gt 0 ]; do case "$1" in --*) A[${1#--}]=$2; shift 2 ;; *) shift ;; esac; done
  echo "$cmd ${A[row]:-}${A[step]:-}" >> "$FAKE_LOG"
  case "$cmd" in
    vrepro) echo "{\"passed\": ${FAKE_VREPRO:-true}}" > "${A[out]}"; exit 0 ;;
    eval) echo x > "${A[out]}"; exit 0 ;;
  esac
fi
exec __PY__ "$@"
'''

ALL = ["vrepro ", "eval DINOWM"] + [f"eval PTC{s}" for s in (53014, 55053, 57092, 59131, 61170)]


def t5():
    fake = TD / "fakepy"
    fake.write_text(FAKE.replace("__PY__", str(PY)))
    fake.chmod(0o755)
    first_stop = json.dumps({"diverged": [], "first_run_stopped": [{"arm": "PT-C (pour)", "seed": 0, "step": 10}]}, indent=1)
    diverged = json.dumps({"diverged": [{"arm": "PT-C (pour)", "seed": 0, "step": 12}], "first_run_stopped": [{"arm": "PT-C (pour)", "seed": 0, "step": 10}]}, indent=1)
    cases = (("ok", {}, True, None, 0, ALL, "POUR_EVAL_DONE"), ("vrepro", {"FAKE_VREPRO": "false"}, True, None, 3, ALL[:1], "STOP_vrepro"),
             ("train", {}, False, None, 3, ALL[:2], "STOP_train"), ("first_stop", {}, True, first_stop, 0, ALL, "POUR_EVAL_DONE"),
             ("diverged", {}, False, diverged, 0, ALL[:2], "POUR_EVAL_DIVERGED_s0"))
    for name, extra, done, status, rc_want, calls, marker in cases:
        runs, trs = TD / f"r_{name}", TD / f"t_{name}"
        (runs / "pour").mkdir(parents=True)
        if done:
            (trs / "PTC_pour_s0").mkdir(parents=True)
            (trs / "PTC_pour_s0" / "TRAIN_DONE").write_text("x")
        if status:
            (runs / "pour" / "run_status_s0.json").write_text(status)
        env = dict(ENV, PO_PY=str(fake), PO_RUNS=str(runs), PO_TRAIN_RUNS=str(trs), FAKE_LOG=str(TD / f"log_{name}"), **extra)
        p = subprocess.run(["bash", str(PO / "run_po_pour_eval.sh"), "0"], capture_output=True, text=True, env=env)
        L = (TD / f"log_{name}").read_text().split("\n")[:-1] if (TD / f"log_{name}").exists() else []
        ok = p.returncode == rc_want and (runs / "pour" / marker).exists() and L == calls
        check(f"5 runner: {name}", ok, (p.returncode, L, p.stdout[-200:], p.stderr[-200:]))


try:
    for t in (t1, t2_4, t5):
        try:
            t()
        except Exception as e:  # noqa: BLE001
            check(f"{t.__name__} raised", False, f"{type(e).__name__}: {e}")
finally:
    shutil.rmtree(TD, ignore_errors=True)
print(f"{N[0] - len(FAILS)}/{N[0]} passed" + (f"; FAILED: {FAILS}" if FAILS else ""))
raise SystemExit(1 if FAILS else 0)
