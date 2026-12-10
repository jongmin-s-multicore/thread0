#!/bin/bash
# (v3: the chain calls run_gen_acwm_v9.sh by default and writes WARN_paired20_n_below_18 (no stop) when fewer than 18 of the 20 paired episodes are left; the rest is run_scene_chain.sh) # run_scene_chain_v3.sh: one scene of the grain-and-layer choice (design 20261209_sand_acwm_match 30.4; Coder0 2026-12-09), in the design's order, stopping at the first scene that fails a condition:
#   settle -> tuneamt (area per amount) -> bench (generation time rule, with the mp4 encoding, in 24 hours) -> smoke (V-settle and V-amount pass) -> contactgate (C1 and C2 of design 32) -> c1 (C1 median; its range is no condition)
# usage: CUDA_VISIBLE_DEVICES=0 bash run_scene_chain_v3.sh <name> <radius> <layers> <friction> [nx1]
#   e.g. bash run_scene_chain_v3.sh r0.05_L2_mu1.0 0.05 2 1.0        nx1 (the start guess of the side of the 1.0x grid in particles): default 35 for r 0.05, 50 for r 0.035, 21 for r 0.075
# Output $SC_OUT (default $ROOT/runs/sand_sim/acwm_match/scenes)/<name>/: settle/, tuneamt/, bench/, smoke/, contactgate/, c1/ (the modes' folders of run_gen_acwm_v9.sh with SA_OUT set to it), scene.json (the
# verdicts so far) and the marker SCENE_DONE (all conditions passed) or STOP_<step> (the step that failed; the earlier outputs stay). A finished step (its output exists) is skipped, so the chain can restart.
# Settings: SC_ROOT, SC_OUT, SA_WORKERS (2, for the time rule), SC_PER_BENCH (3), SC_PER_SMOKE (20), SC_PER_CONTACT (100), SC_HOURS (24), SC_RUN (the runner, default run_gen_acwm_v9.sh next to this file).
# The friction is "friction" (settling and pushing the same; no friction_settle, design 22). The chain does not decide the scene: V-look (two people) and the C1 median (closest to 1.23) are the Designer's steps.
ROOT=${SC_ROOT:-$DINO_WORK}
NAME=${1:-}; R=${2:-}; L=${3:-}; MU=${4:-}
[ -n "$NAME" ] && [ -n "$R" ] && [ -n "$L" ] && [ -n "$MU" ] || { echo "usage: run_scene_chain_v3.sh <name> <radius> <layers> <friction> [nx1]"; exit 2; }
case $R in 0.05) NX_DEFAULT=35 ;; 0.035) NX_DEFAULT=50 ;; 0.075) NX_DEFAULT=21 ;; *) NX_DEFAULT=30 ;; esac
NX1=${5:-$NX_DEFAULT}
HERE=$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")
RUN=${SC_RUN:-$HERE/run_gen_acwm_v9.sh}
PYBIN=${SC_PY:-$ROOT/envs/dino_wm/bin/python}
OUT=${SC_OUT:-$ROOT/runs/sand_sim/acwm_match/scenes}/$NAME
WORKERS=${SA_WORKERS:-2}
HOURS=${SC_HOURS:-24}
mkdir -p "$OUT" || exit 2
say() { echo "$(date -u +%FT%TZ) [$NAME] $*"; }
stop() { say "STOP $1: $2"; echo "1 $(date -u +%FT%TZ) $2" > "$OUT/STOP_$1"; exit 1; }
[ -e "$OUT/SCENE_DONE" ] && { say "SCENE_DONE exists"; exit 0; }
for f in "$OUT"/STOP_*; do [ -e "$f" ] && { say "$f exists: move it away to start again"; exit 2; }; done
BASE=$OUT/base.json
[ -e "$BASE" ] || echo "{\"radius\": $R, \"layers\": $L, \"nx1\": $NX1, \"friction\": $MU}" > "$BASE"
export SA_OUT=$OUT
run() { local mode=$1; shift; env "$@" bash "$RUN" "$mode"; }
jget() { $PYBIN -c "import json,sys; d=json.load(open(sys.argv[1])); print(eval(sys.argv[2]))" "$1" "$2"; }
say "chain: radius $R layers $L friction $MU nx1 $NX1 -> $OUT"
# 1 settle
[ -e "$OUT/settle/cfg_settle.json" ] || run settle SA_CONFIG="$BASE" SA_PER=4 || stop settle "no settling length works (settle/settle.json)"
[ -e "$OUT/settle/cfg_settle.json" ] || stop settle "settle/cfg_settle.json is missing"
# 2 area per amount
[ -e "$OUT/tuneamt/cfg_amt.json" ] || run tuneamt SA_CONFIG="$OUT/settle/cfg_settle.json" SA_PER=4 || stop tuneamt "the area per amount did not tune (tuneamt/tune_amounts.json)"
CFG=$OUT/tuneamt/cfg_amt.json
[ -e "$CFG" ] || stop tuneamt "tuneamt/cfg_amt.json is missing"
# 3 time rule (bench has no mp4 encoding: about 1 s per episode is added; the S counts are 3,300 episodes)
if [ ! -e "$OUT/bench_cfg_amt/bench.json" ]; then run bench SA_CONFIG="$CFG" SA_PER="${SC_PER_BENCH:-3}" || stop bench "bench failed"; fi
B=$(ls -d "$OUT"/bench_*/bench.json 2>/dev/null | head -1)
[ -n "$B" ] || stop bench "bench.json is missing"
TH=$(jget "$B" "round((d['projected_hours_S_one_worker'] + d['episodes_S'] / 3600.0) / $WORKERS, 2)")
echo "{\"hours_per_host_with_encoding\": $TH, \"workers\": $WORKERS, \"rule_hours\": $HOURS}" > "$OUT/time.json"
[ "$($PYBIN -c "print(int($TH <= $HOURS))")" = 1 ] || stop time "the generation takes $TH hours with $WORKERS workers (more than $HOURS)"
# 4 smoke: V-settle and V-amount
[ -e "$OUT/smoke/checks.json" ] || run smoke SA_CONFIG="$CFG" SA_PER="${SC_PER_SMOKE:-20}" || true
[ -e "$OUT/smoke/checks.json" ] || stop smoke "smoke/checks.json is missing"
[ "$(jget "$OUT/smoke/checks.json" "int(d['V-settle']['passed'] and d['V-amount']['passed'])")" = 1 ] || stop smoke "V-settle or V-amount did not pass (smoke/checks.json)"
# 5 contact gate
[ -e "$OUT/contactgate/contact_gate.json" ] || run contactgate SA_CONFIG="$CFG" SA_PER="${SC_PER_CONTACT:-100}" || true
[ -e "$OUT/contactgate/contact_gate.json" ] || stop contact "contactgate/contact_gate.json is missing"
NK=$(jget "$OUT/contactgate/contact_gate.json" "d.get('paired20', {}).get('n_kept', 'n/a')")
WB=$(jget "$OUT/contactgate/contact_gate.json" "int(bool(d.get('paired20', {}).get('stability_warning_n_below_18', False)))")
[ "$WB" = 1 ] && { say "WARNING: only $NK of 20 paired episodes left (dropped: $(jget "$OUT/contactgate/contact_gate.json" "d['paired20']['dropped_episodes']")): tell Lab and the Designer"; echo "$NK of 20 pairs" > "$OUT/WARN_paired20_n_below_18"; }
[ "$(jget "$OUT/contactgate/contact_gate.json" "int(d['passed']['all'])")" = 1 ] || stop contact "a contact gate did not pass (contactgate/contact_gate.json)"
# 6 C1 (its range is no condition: the exit code 3 of c1 is not a stop)
[ -e "$OUT/c1/c1.json" ] || run c1 SA_CONFIG="$CFG" || true
[ -e "$OUT/c1/c1.json" ] || stop c1 "c1/c1.json is missing"
C1=$(jget "$OUT/c1/c1.json" "d.get('C1_median', d.get('c1_median', 'n/a'))")
echo "{\"name\": \"$NAME\", \"radius\": $R, \"layers\": $L, \"friction\": $MU, \"hours_per_host_with_encoding\": $TH, \"paired20_n_kept\": \"$NK\", \"C1_median\": \"$C1\", \"config\": \"$CFG\", \"utc\": \"$(date -u +%FT%TZ)\"}" > "$OUT/scene.json"
echo "0 $(date -u +%FT%TZ) conditions 1-3 passed; V-look and the C1 median are the Designer's steps" > "$OUT/SCENE_DONE"
say "SCENE_DONE: time $TH h, C1 median $C1"
