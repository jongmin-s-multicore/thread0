#!/bin/bash
# Smoke test of run_eval_lr.sh on the CPU (Coder 2026-11-19, CS3 small check). The REAL evaluation code runs, on two episodes of two sizes, with the training states of the 30-epoch run of seed 0 at the epochs 29 and 30 as the "lowered run"
# (symbolic links in $S/train_out), under another label and merged-model tag (ML_LABEL_TAG=mid4Ssmoke) so that no name of the real run is used. The merged checkpoints are written to train_runs/outputs/train_cloth_sim_h1f5_mid4Ssmoke_s0
# (removed at the end). What it shows: the steps run in order, the merge, the merge check, the evaluation parts, the completeness checks, the VS4 re-evaluation and its check (the part has two sizes and two episodes, so VS4 cannot pass:
# NOTIFY_LAB_VS4_s0 must be written and the chain must go on with rc 0).
# usage: bash results/lab/cloth_mid4_lr/smoke/run_eval_smoke.sh
ROOT=${DINO_WORK:?set DINO_WORK}
S=${SMOKE_DIR:-$ROOT/runs/lab/cloth_mid4_lr_smoke}/eval
R=$ROOT/results/lab/cloth_mid4_lr
rm -rf $S; mkdir -p $S/train_out $S/results/values
for e in 29 30; do ln -s $ROOT/runs/lab/cloth_mid4_longer/train/out/train_cloth_sim_h1f5_mid4_s0_ep$e.pt $S/train_out/train_cloth_sim_h1f5_mid4_s0_ep$e.pt; done
env -i HOME=$HOME PATH=/usr/local/bin:/usr/bin:/bin LANG=C.UTF-8 MS_OUT=$S MS_RESULTS=$S/results MS_TRAIN_OUT=$S/train_out ML_SKIP_TRAIN_CHECK=1 ML_ALLOW_OTHER_GPU=1 ML_EXPECT_GPU= ML_LABEL_TAG=mid4Ssmoke \
  ML_EVAL_EPOCHS=29,30 MS_MAX_EPS=2 MS_SIZES=a060,a080 MS_DEVICE=cpu MS_GPU=0 ML_EVAL_JOBS=mid4:0 bash $R/run_eval_lr.sh > $S/chain.log 2>&1
echo "chain rc $?" | tee $S/rc.txt
M=$ROOT/train_runs/outputs/train_cloth_sim_h1f5_mid4Ssmoke_s0
python3 -I -B - $S $M <<'PYV'
import json, os, sys
S, M = sys.argv[1:3]
txt = open(f"{S}/chain.log").read()
rc = int(open(f"{S}/rc.txt").read().split()[-1])
steps = [l.split() for l in open(f"{S}/leval/steps_gpu0.txt")] if os.path.exists(f"{S}/leval/steps_gpu0.txt") else []
res = []
chk = lambda what, ok: res.append((what, bool(ok)))
chk("chain rc 0", rc == 0)
chk("seven steps, all rc 0", len(steps) == 7 and all(s[1] == "0" for s in steps))
chk("step order e2a preconditions, e2b vs4_eval, e2c vs4_check, e2d merge, e2e merge_check, e2f eval, e2g checks", [s[0].split("_", 2)[0] + "_" + s[0].split("_")[-1] for s in steps] == ["e2a_preconditions", "e2b_eval", "e2c_check", "e2d_merge", "e2e_check", "e2f_eval", "e2g_checks"])
chk("merged checkpoints of epochs 29 and 30", all(os.path.exists(f"{M}/checkpoints/model_{e}.pth") for e in (29, 30)))
chk("part of the run with the labels of epochs 29 and 30", os.path.exists(f"{S}/leval/eval/part_mid4Ssmoke_s0.npz") and open(f"{S}/leval/eval/part_mid4Ssmoke_s0.rc").read().strip() == "0")
chk("part of VS4 with the label mid4L_s0_e30", os.path.exists(f"{S}/leval/eval/part_vs4_s0.npz") and open(f"{S}/leval/eval/part_vs4_s0.rc").read().strip() == "0")
mc = f"{S}/leval/check/merge_check_mid4Ssmoke_s0.json"
chk("merge check pass", os.path.exists(mc) and json.load(open(mc)).get("pass") is True)
cc = f"{S}/leval/check/complete_mid4Ssmoke_s0.json"
chk("completeness check of the part pass (labels, sizes, episodes, names, script)", os.path.exists(cc) and json.load(open(cc)).get("pass") is True)
v4 = f"{S}/results/values/vs4_s0.json"
chk("VS4 json written and not pass (two episodes, two sizes)", os.path.exists(v4) and json.load(open(v4)).get("pass") is False)
chk("NOTIFY_LAB_VS4_s0 written and the chain went on", os.path.exists(f"{S}/leval/NOTIFY_LAB_VS4_s0") and os.path.exists(f"{S}/leval/EVAL_DONE_mid4Ssmoke_s0"))
chk("markers LEVAL_DONE_gpu0", os.path.exists(f"{S}/leval/LEVAL_DONE_gpu0"))
w = max(len(a) for a, _ in res)
for a, ok in res:
    print(f"{'ok  ' if ok else 'FAIL'} {a}")
print("ALL AS EXPECTED" if all(o for _, o in res) else "SOME NOT AS EXPECTED")
sys.exit(0 if all(o for _, o in res) else 1)
PYV
prc=$?
[ -d "$M" ] && case "$M" in $ROOT/train_runs/outputs/train_cloth_sim_h1f5_mid4Ssmoke_s0) rm -rf "$M"; echo "removed $M" ;; esac
exit $prc
