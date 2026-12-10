"""Test of run_scene_chain_v3.sh (design 20261209_sand_acwm_match 30.2 (a) and 30.4; Coder0 2026-12-09): the chain of run_scene_chain.sh with the v9 runner by default and the dropped-pair warning. No GPU, no pyflex:
a fake runner (SC_RUN) writes the output files of the modes. No result value is printed.
  1 SHA256SUMS_gen_acwm_v9 holds this file; bash -n
  2 20 pairs left: no WARN file, scene.json has paired20_n_kept "20", SCENE_DONE; 17 pairs left: WARN_paired20_n_below_18 ("17 of 20 pairs") and still SCENE_DONE (the scene is not dropped for it); 18 pairs: no WARN
  3 a warning together with a failed contact gate: STOP_contact and the WARN file; an older contact_gate.json without paired20 does not break the chain (paired20_n_kept "n/a", no WARN)
usage: CUDA_VISIBLE_DEVICES= python3 results/lab/shared/coder/run_test_clean.py -- python3 results/sand_sim/acwm_match/tests/test_scene_chain_v3.py
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
AM = HERE.parent
ROOT = AM.parents[2]
TD = Path(tempfile.mkdtemp(prefix="scene_chain_v3_", dir=os.environ.get("TMPDIR") or None))
FAILS, N = [], [0]


def check(name, ok, info=""):
    N[0] += 1
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f"  ({str(info)[-500:]})" if (not ok and str(info)) else ""), flush=True)
    if not ok:
        FAILS.append(name)


FAKE = r'''#!/bin/bash
echo "$1 $SA_CONFIG" >> "$FAKE_DIR/calls"
flag() { [ -e "$FAKE_DIR/$1" ]; }
case $1 in
settle) mkdir -p "$SA_OUT/settle"; echo '{"settle": 180}' > "$SA_OUT/settle/cfg_settle.json" ;;
tuneamt) mkdir -p "$SA_OUT/tuneamt"; echo '{"settle": 180}' > "$SA_OUT/tuneamt/cfg_amt.json" ;;
bench) B="$SA_OUT/bench_$(basename "$SA_CONFIG" .json)"; mkdir -p "$B"; echo '{"projected_hours_S_one_worker": 10, "episodes_S": 3300}' > "$B/bench.json" ;;
smoke) mkdir -p "$SA_OUT/smoke"; echo '{"V-settle": {"passed": true}, "V-amount": {"passed": true}}' > "$SA_OUT/smoke/checks.json" ;;
contactgate) mkdir -p "$SA_OUT/contactgate"; P=true; flag contact_false && P=false; NK=$(cat "$FAKE_DIR/n_kept" 2>/dev/null || echo 20); W=false; [ "$NK" -lt 18 ] && W=true
  if flag no_paired20; then echo "{\"passed\": {\"all\": $P}}" > "$SA_OUT/contactgate/contact_gate.json"
  else echo "{\"passed\": {\"all\": $P}, \"paired20\": {\"n_kept\": $NK, \"dropped_episodes\": [1, 2, 3], \"stability_warning_n_below_18\": $W}}" > "$SA_OUT/contactgate/contact_gate.json"; fi
  flag contact_false && exit 3 ;;
c1) mkdir -p "$SA_OUT/c1"; echo '{"C1_median": 1.31}' > "$SA_OUT/c1/c1.json" ;;
*) exit 9 ;;
esac
exit 0
'''
(TD / "fake_run.sh").write_text(FAKE)


def chain(name, flags=()):
    fd = TD / f"fake_{name}"
    fd.mkdir(exist_ok=True)
    for f in flags:
        (fd / f.split("=")[0]).write_text(f.split("=")[1] if "=" in f else "")
    env = dict(os.environ, SC_RUN=str(TD / "fake_run.sh"), SC_OUT=str(TD / "scenes"), FAKE_DIR=str(fd), SC_PY=str(ROOT / "envs" / "dino_wm" / "bin" / "python"), CUDA_VISIBLE_DEVICES="")
    p = subprocess.run(["bash", str(AM / "run_scene_chain_v3.sh"), name, "0.05", "2", "1.0"], capture_output=True, text=True, env=env)
    return p, TD / "scenes" / name


def t1_3():
    p = subprocess.run(["sha256sum", "-c", "SHA256SUMS_gen_acwm_v9"], cwd=AM, capture_output=True, text=True)
    check("1 SHA256SUMS_gen_acwm_v9", p.returncode == 0, p.stdout + p.stderr)
    check("1 bash -n", subprocess.run(["bash", "-n", str(AM / "run_scene_chain_v3.sh")]).returncode == 0)
    p, out = chain("n20")
    sc = json.load(open(out / "scene.json"))
    check("2 20 pairs left: SCENE_DONE, no WARN file, scene.json paired20_n_kept 20", p.returncode == 0 and (out / "SCENE_DONE").exists() and not (out / "WARN_paired20_n_below_18").exists() and sc["paired20_n_kept"] == "20", (p.stdout[-300:], p.stderr[-300:]))
    p, out = chain("n17", ["n_kept=17"])
    sc = json.load(open(out / "scene.json"))
    check("2 17 pairs left: the WARN file ('17 of 20 pairs') and still SCENE_DONE; the console says WARNING", p.returncode == 0 and (out / "SCENE_DONE").exists() and (out / "WARN_paired20_n_below_18").read_text().strip() == "17 of 20 pairs"
          and sc["paired20_n_kept"] == "17" and "WARNING" in p.stdout, (p.stdout[-300:], p.stderr[-300:]))
    p, out = chain("n18", ["n_kept=18"])
    check("2 18 pairs left: no WARN file", p.returncode == 0 and not (out / "WARN_paired20_n_below_18").exists() and json.load(open(out / "scene.json"))["paired20_n_kept"] == "18")
    p, out = chain("n17f", ["n_kept=17", "contact_false"])
    check("3 a warning and a failed gate: STOP_contact and the WARN file, exit 1", p.returncode == 1 and (out / "STOP_contact").exists() and (out / "WARN_paired20_n_below_18").exists() and not (out / "SCENE_DONE").exists(), (p.returncode, sorted(f.name for f in out.iterdir())))
    p, out = chain("old", ["no_paired20"])
    check("3 a contact_gate.json without paired20 (an older version): SCENE_DONE, paired20_n_kept n/a, no WARN", p.returncode == 0 and json.load(open(out / "scene.json"))["paired20_n_kept"] == "n/a" and not (out / "WARN_paired20_n_below_18").exists(), (p.returncode, p.stderr[-300:]))


try:
    t1_3()
finally:
    shutil.rmtree(TD, ignore_errors=True)
print(f"{N[0] - len(FAILS)}/{N[0]} passed" + (f"; FAILED: {FAILS}" if FAILS else ""))
sys.exit(1 if FAILS else 0)
