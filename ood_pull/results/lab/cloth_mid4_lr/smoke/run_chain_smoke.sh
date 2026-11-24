#!/bin/bash
# Smoke test of run_train_lr.sh and run_train_lr_pair.sh with the FAKE trainer (fake_trainer_lr.py): CPU only, no GPU, no training (Coder 2026-11-19, CS2 small checks).
# Cases (each its own MS_OUT under $SMOKE_DIR, default runs/lab/cloth_mid4_lr_smoke; the reference of the 30-epoch run is a fake one in $SMOKE_DIR/ref, the list of the 30-epoch run is the real one):
#   A_single_good      run_train_lr.sh mid4:0, the REAL --list_only, check_split_l.py and the equality with the list of the 30-epoch run; expected rc 0, VS1 and VS2 pass, TRAIN_DONE
#   B_single_badlr     mid4:3, the learning rate is not dropped at epoch 16: the live VS2 watcher must stop the run; expected rc != 0, STOPPED_BY_WATCHER_VS2, fewer than 30 epochs, TRAIN_FAILED
#   C_single_vs1       mid4:0, epoch 10 differs from the 30-epoch run's: VS1 fails, the chain goes on; expected rc 0, NOTIFY_LAB_VS1, vs1.pass false, vs2.pass true
#   D_pair_good        run_train_lr_pair.sh mid4:1 mid4:2 (real list_only of the pair command and its checks); expected rc 0, VS1 and VS2 pass of both seeds
#   E_pair_badlr       the pair with a learning rate that is not dropped: expected rc != 0, a STOPPED_BY_WATCHER_VS2 file, fewer than 30 epochs
#   F1_vs3_missing     no values/vs3.json: expected rc != 0 at 1a_vs3;  F2_vs3_other_trainer  a vs3.json that is for another trainer: expected rc != 0;  F3_vs3_ok  a vs3.json for this trainer: expected rc 0
# usage: bash results/lab/cloth_mid4_lr/smoke/run_chain_smoke.sh   (about 6 minutes; prints the table at the end, exit code 0 when every case is as expected)
ROOT=${DINO_WORK:?set DINO_WORK}
S=${SMOKE_DIR:-$ROOT/runs/lab/cloth_mid4_lr_smoke}
R=$ROOT/results/lab/cloth_mid4_lr
FAKE=../results/lab/cloth_mid4_lr/smoke/fake_trainer_lr.py   # relative to thread0, as ML_TRAIN_SCRIPT is
PY=$ROOT/envs/dino_wm/bin/python
rm -rf $S; mkdir -p $S
env -i HOME=$HOME PATH=$ROOT/envs/dino_wm/bin:/usr/bin:/bin CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 $PY -I -B $R/smoke/fake_trainer_lr.py --make_ref $S/ref
run_case() {  # run_case <name> <chain file> [VAR=value ...]
  local name=$1 chain=$2; shift 2
  mkdir -p $S/$name/results/values
  [ -n "${PRE:-}" ] && eval "$PRE"
  env -i HOME=$HOME PATH=/usr/local/bin:/usr/bin:/bin LANG=C.UTF-8 MS_OUT=$S/$name MS_RESULTS=$S/$name/results MS_FORCE=1 ML_SKIP_VS3=1 ML_REF_DIR=$S/ref ML_TRAIN_SCRIPT=$FAKE MS_WATCH_POLL=1 FAKE_SLEEP=0.4 "$@" \
    bash $R/$chain > $S/$name/chain.log 2>&1
  echo "case $name: chain rc $?" | tee -a $S/rcs.txt
}
run_case A_single_good run_train_lr.sh ML_RUNS=mid4:0
run_case_rel() {  # as run_case, but the chain is started with a path relative to the machine root, the way the usage line in its header starts it (Engineer 2026-11-19 03:09 UTC: place_json failed then)
  local name=$1 chain=$2; shift 2
  mkdir -p $S/$name/results/values
  (cd $ROOT && env -i HOME=$HOME PATH=/usr/local/bin:/usr/bin:/bin LANG=C.UTF-8 MS_OUT=$S/$name MS_RESULTS=$S/$name/results MS_FORCE=1 ML_SKIP_VS3=1 ML_REF_DIR=$S/ref ML_TRAIN_SCRIPT=$FAKE MS_WATCH_POLL=1 FAKE_SLEEP=0.4 "$@" \
    bash results/lab/cloth_mid4_lr/$chain > $S/$name/chain.log 2>&1)
  echo "case $name: chain rc $?" | tee -a $S/rcs.txt
}
if command grep -q CHAIN_ABS $R/lr_chain_lib.sh; then REL=1; else REL=0; echo "note: lr_chain_lib.sh is the reviewed version that needs an absolute chain path: the relative-path cases are skipped (the fixed version is lr_chain_lib.sh.fix1)" | tee -a $S/rcs.txt; fi
[ $REL = 1 ] && run_case_rel A2_single_relative_path run_train_lr.sh ML_RUNS=mid4:0 ML_SKIP_SPLIT_CHECK=1
run_case B_single_badlr run_train_lr.sh ML_RUNS=mid4:3 ML_SKIP_SPLIT_CHECK=1 FAKE_BAD_LR=1
run_case C_single_vs1 run_train_lr.sh ML_RUNS=mid4:0 ML_SKIP_SPLIT_CHECK=1 FAKE_BREAK_VS1=1
run_case D_pair_good run_train_lr_pair.sh
[ $REL = 1 ] && run_case_rel D2_pair_relative_path run_train_lr_pair.sh ML_SKIP_SPLIT_CHECK=1
run_case E_pair_badlr run_train_lr_pair.sh ML_SKIP_SPLIT_CHECK=1 FAKE_BAD_LR=1
run_case F1_vs3_missing run_train_lr.sh ML_RUNS=mid4:0 ML_SKIP_SPLIT_CHECK=1 ML_SKIP_VS3=0
PRE="echo '{\"pass\": true, \"files\": {\"predictor_multi_lr\": {\"sha256\": \"00\"}, \"predictor_multi\": {\"sha256\": \"$(sha256sum $ROOT/thread0/repro/colab/predictor_multi.py | cut -c1-64)\"}}}' > $S/F2_vs3_other_trainer/results/values/vs3.json"
run_case F2_vs3_other_trainer run_train_lr.sh ML_RUNS=mid4:0 ML_SKIP_SPLIT_CHECK=1 ML_SKIP_VS3=0
PRE="echo '{\"pass\": true, \"files\": {\"predictor_multi_lr\": {\"sha256\": \"$(sha256sum $R/smoke/fake_trainer_lr.py | cut -c1-64)\"}, \"predictor_multi\": {\"sha256\": \"$(sha256sum $ROOT/thread0/repro/colab/predictor_multi.py | cut -c1-64)\"}}}' > $S/F3_vs3_ok/results/values/vs3.json"
run_case F3_vs3_ok run_train_lr.sh ML_RUNS=mid4:0 ML_SKIP_SPLIT_CHECK=1 ML_SKIP_VS3=0
PRE=
REL=$REL python3 -I -B - $S <<'PYV'
import json, os, sys
S = sys.argv[1]
rc = {l.split()[1].rstrip(":"): int(l.split()[-1]) for l in open(f"{S}/rcs.txt") if l.startswith("case ")}
REL = os.environ.get("REL") == "1"
def jl(case, name):
    p = f"{S}/{case}/train/out/train_cloth_sim_h1f5_{name}.jsonl"
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []
def lrj(case, name):
    p = f"{S}/{case}/train/check/lr_{name}.json"
    return json.load(open(p)) if os.path.exists(p) else None
ex = lambda case, f: os.path.exists(f"{S}/{case}/train/{f}")
txt = lambda case: open(f"{S}/{case}/chain.log").read()
last = lambda case, name: max([r["epoch"] for r in jl(case, name)] or [-1])
res = []
def chk(case, what, ok):
    res.append((case, what, bool(ok)))
a = lrj("A_single_good", "mid4_s0")
chk("A_single_good", "rc 0", rc["A_single_good"] == 0)
chk("A_single_good", "VS1 and VS2 pass", a and a["pass"] == {"vs1": True, "vs2": True})
chk("A_single_good", "TRAIN_DONE and DRIVER_DONE_mid4_s0 rc 0", ex("A_single_good", "TRAIN_DONE") and open(f"{S}/A_single_good/train/DRIVER_DONE_mid4_s0").read().split()[0] == "0")
chk("A_single_good", "list equals the list of the 30-epoch run (real list_only)", "the training list equals the list of the 30-epoch run" in txt("A_single_good"))
chk("A_single_good", "epochs 1-30 and 123,750 steps", a and a["vs2"]["n_epochs_ok"] == 30 and a["vs2"]["steps_total_last_epoch"] == 123750)
pl = lambda case, name: json.load(open(f"{S}/{case}/train/place_{name}.json")) if os.path.exists(f"{S}/{case}/train/place_{name}.json") else None
pa = pl("A_single_good", "mid4_s0")
chk("A_single_good", "place_mid4_s0.json: training GPU 1, tokens on GPU 1, tf32 and bf16 autocast, torch version, trainer sha256", pa and pa["training_gpu"]["gpu_index"] == 1 and pa["token_gpu"]["gpu_index"] == 1 and pa["precision"] == {"tf32": True, "bf16_autocast": True, "source": "the options --tf32 and --amp of the command"} and pa["software"]["torch"] and len(pa["trainer"]["sha256"]) == 64)
pr = pl("A2_single_relative_path", "mid4_s0") if REL else None
if REL:
  chk("A2_single_relative_path", "started with a relative chain path: rc 0 and the place record is written with an absolute chain path, its sha256 and the library sha256", rc["A2_single_relative_path"] == 0 and pr and os.path.isabs(pr["chain"]["path"]) and len(pr["chain"]["sha256"] or "") == 64 and len(pr["lib"]["sha256"] or "") == 64 and "lr_chain_lib.sh sha256" in txt("A2_single_relative_path"))
q1, q2 = (pl("D2_pair_relative_path", "mid4_s1"), pl("D2_pair_relative_path", "mid4_s2")) if REL else (None, None)
if REL:
  chk("D2_pair_relative_path", "pair started with a relative chain path: rc 0 and both place records are written with the chain sha256", rc["D2_pair_relative_path"] == 0 and q1 and q2 and len(q1["chain"]["sha256"] or "") == 64 and len(q2["chain"]["sha256"] or "") == 64)
p1, p2 = pl("D_pair_good", "mid4_s1"), pl("D_pair_good", "mid4_s2")
chk("D_pair_good", "place json of both seeds: seed 1 on GPU 0, seed 2 on GPU 1, tokens on GPU 0", p1 and p2 and p1["training_gpu"]["gpu_index"] == 0 and p2["training_gpu"]["gpu_index"] == 1 and p1["token_gpu"]["gpu_index"] == 0 and p2["token_gpu"]["gpu_index"] == 0 and p1["cuda_device_of_the_run"] == "cuda:0" and p2["cuda_device_of_the_run"] == "cuda:1")
chk("B_single_badlr", "rc != 0", rc["B_single_badlr"] != 0)
chk("B_single_badlr", "STOPPED_BY_WATCHER_VS2_mid4_s3 and TRAIN_FAILED", ex("B_single_badlr", "STOPPED_BY_WATCHER_VS2_mid4_s3") and ex("B_single_badlr", "TRAIN_FAILED"))
chk("B_single_badlr", "stopped before epoch 30", 15 < last("B_single_badlr", "mid4_s3") < 30)
c = lrj("C_single_vs1", "mid4_s0")
chk("C_single_vs1", "rc 0 (VS1 failing does not fail the chain)", rc["C_single_vs1"] == 0)
chk("C_single_vs1", "NOTIFY_LAB_VS1 and vs1.pass false, vs2.pass true", ex("C_single_vs1", "NOTIFY_LAB_VS1_mid4_s0") and c and c["pass"] == {"vs1": False, "vs2": True})
chk("C_single_vs1", "VS1 failure names epoch 10", c and c["vs1"]["per_epoch"]["10"]["pass"] is False and c["vs1"]["per_epoch"]["5"]["pass"] is True)
d1, d2 = lrj("D_pair_good", "mid4_s1"), lrj("D_pair_good", "mid4_s2")
chk("D_pair_good", "rc 0", rc["D_pair_good"] == 0)
chk("D_pair_good", "VS1 and VS2 pass of both seeds", d1 and d2 and d1["pass"] == {"vs1": True, "vs2": True} and d2["pass"] == {"vs1": True, "vs2": True})
chk("D_pair_good", "list of the pair equals the list of the 30-epoch run", "the list of the pair command equals the list of the 30-epoch run" in txt("D_pair_good"))
chk("D_pair_good", "params json of the pair", ex("D_pair_good", "pair/params_mid4_s1_mid4_s2.json"))
chk("E_pair_badlr", "rc != 0", rc["E_pair_badlr"] != 0)
chk("E_pair_badlr", "a STOPPED_BY_WATCHER_VS2 file and TRAIN_FAILED", (ex("E_pair_badlr", "STOPPED_BY_WATCHER_VS2_mid4_s1") or ex("E_pair_badlr", "STOPPED_BY_WATCHER_VS2_mid4_s2")) and ex("E_pair_badlr", "TRAIN_FAILED"))
chk("E_pair_badlr", "stopped before epoch 30 (both seeds are one process)", 15 < last("E_pair_badlr", "mid4_s1") < 30 and 15 < last("E_pair_badlr", "mid4_s2") < 30)
chk("F1_vs3_missing", "rc != 0 and the chain says that vs3.json is missing", rc["F1_vs3_missing"] != 0 and "vs3.json: VS3 (vs3_check_lr.py) has not run" in txt("F1_vs3_missing"))
chk("F2_vs3_other_trainer", "rc != 0 and the chain says VS3 does not belong to this trainer", rc["F2_vs3_other_trainer"] != 0 and "VS3 record" in txt("F2_vs3_other_trainer"))
chk("F3_vs3_ok", "rc 0 with a vs3.json of this trainer", rc["F3_vs3_ok"] == 0 and "VS3 passed" in txt("F3_vs3_ok"))
width = max(len(c) for c, _, _ in res)
for case, what, ok in res:
    print(f"{'ok  ' if ok else 'FAIL'} {case:<{width}} {what}")
print("ALL AS EXPECTED" if all(o for _, _, o in res) else "SOME CASES NOT AS EXPECTED")
sys.exit(0 if all(o for _, _, o in res) else 1)
PYV
