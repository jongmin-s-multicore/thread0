#!/usr/bin/env bash
# LH-P K0: real-frame readout of the CLS token (before the projector) and of the projector output, for the nine checkpoints of the
# plan: A0 B0 C0 A1 B1 C1 (step 61,170) and the LeWM runs run1 run2 run3 (weights_epoch_10.pt). No training, no predictor.
# One process per call, the checkpoints one after the other (about 4 minutes each on a GPU, estimate); a checkpoint with
# k0_<NAME>.json is skipped. The notes (notes/lehami.md, rule supplement of 2026-11-27 09:15Z) read every checkpoint on the GPU kind of
# its stored LH-P evaluation, so the nine are read in two calls, one per GPU kind:
#   RTX 3090:    A0 C0 run3             LH_K0_KIND=3090    (or LH_K0_NAMES="A0 C0 run3")
#   RTX 3090 Ti: B0 A1 B1 C1 run1 run2  LH_K0_KIND=3090ti  (or LH_K0_NAMES="B0 A1 B1 C1 run1 run2")
#   LH_K0_KIND=3090   bash results/lehami_phyworld/k0_all.sh      # chooses the GPU index by name when CUDA_VISIBLE_DEVICES is not set
#   LH_K0_KIND=3090ti bash results/lehami_phyworld/k0_all.sh
# Other ways to choose: LH_K0_NAMES="A0 B0" (explicit), LH_K0_SETS="s0 s1 lewm" (s0 = A0 B0 C0, s1 = A1 B1 C1, lewm = run1 run2 run3;
# default when neither is given: all nine on one GPU, which breaks the GPU-kind condition for some of them). Test options:
# LH_DEVICE=cpu, LH_K0_ARGS="--fit-videos 64 --max-eval 8", LH_K0_OUT=<dir>; LH_K0_DRYRUN=1 prints the command and stops.
# Output: runs/lehami_phyworld/k0/k0_<NAME>.{json,npz} and the log k0.log (LH_K0_LOG=<file> for another name, e.g. one log per GPU kind when
# both calls run at the same time); the json has the GPU name, host, weights sha256, code sha256. The log has no readout values.
# The table (CPU): CUDA_VISIBLE_DEVICES= le-wm/.venv/bin/python -I results/lehami_phyworld/k0_table.py --k0 runs/lehami_phyworld/k0 --out <dir>
set -euo pipefail
ROOT=${LH_ROOT:-$DINO_WORK}
PY=$ROOT/le-wm/.venv/bin/python
CODE=$ROOT/results/lehami_phyworld
OUT=${LH_K0_OUT:-$ROOT/runs/lehami_phyworld/k0}
LOG=${LH_K0_LOG:-$OUT/k0.log}
LEWM=$ROOT/train_runs/lewm_phyworld/home/checkpoints
mkdir -p "$OUT"

names=${LH_K0_NAMES:-}
case "${LH_K0_KIND:-}" in
  "") ;;
  3090)   names=${names:-"A0 C0 run3"};            gpu_name="NVIDIA GeForce RTX 3090" ;;
  3090ti) names=${names:-"B0 A1 B1 C1 run1 run2"}; gpu_name="NVIDIA GeForce RTX 3090 Ti" ;;
  *) echo "LH_K0_KIND must be 3090 or 3090ti" >&2; exit 2 ;;
esac
if [ -n "${LH_K0_KIND:-}" ] && [ -z "${CUDA_VISIBLE_DEVICES+x}" ] && [ "${LH_DEVICE:-cuda}" = "cuda" ]; then
  idx=$(nvidia-smi --query-gpu=index,name --format=csv,noheader | awk -F', ' -v n="$gpu_name" '$2==n {print $1; exit}')
  if [ -z "$idx" ]; then echo "no GPU named '$gpu_name' (nvidia-smi --query-gpu=index,name --format=csv,noheader)" >&2; exit 2; fi
  export CUDA_VISIBLE_DEVICES=$idx
fi
if [ -z "$names" ]; then
  for S in ${LH_K0_SETS:-s0 s1 lewm}; do
    case $S in
      s0) names="$names A0 B0 C0" ;;
      s1) names="$names A1 B1 C1" ;;
      lewm) names="$names run1 run2 run3" ;;
      *) echo "unknown set $S (s0 s1 lewm)" >&2; exit 2 ;;
    esac
  done
fi

args=()
for N in $names; do
  case $N in
    A0|B0|C0|A1|B1|C1)
      R=$ROOT/train_runs/lehami_phyworld/arm${N:0:1}_s${N:1:1}
      args+=(--ckpt "$N" "$R" "$R/weights_step61170.pt") ;;
    run1) args+=(--ckpt run1 "$LEWM/lewm_phyworld_parabola"    "$LEWM/lewm_phyworld_parabola/weights_epoch_10.pt") ;;
    run2) args+=(--ckpt run2 "$LEWM/lewm_phyworld_parabola_s1" "$LEWM/lewm_phyworld_parabola_s1/weights_epoch_10.pt") ;;
    run3) args+=(--ckpt run3 "$LEWM/lewm_phyworld_parabola_s2" "$LEWM/lewm_phyworld_parabola_s2/weights_epoch_10.pt") ;;
    *) echo "unknown checkpoint $N (A0 B0 C0 A1 B1 C1 run1 run2 run3)" >&2; exit 2 ;;
  esac
done
if [ -n "${LH_K0_DRYRUN:-}" ]; then
  echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset} $PY -I $CODE/k0_readout.py --out $OUT ${args[*]} --device ${LH_DEVICE:-cuda} --threads ${LH_THREADS:-8} ${LH_K0_ARGS:-}"
  exit 0
fi
echo "k0 start $(date -u +%FT%TZ) checkpoints:$names  CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}" | tee -a "$LOG"
# shellcheck disable=SC2086
$PY -I "$CODE/k0_readout.py" --out "$OUT" "${args[@]}" --device "${LH_DEVICE:-cuda}" --threads "${LH_THREADS:-8}" ${LH_K0_ARGS:-} 2>&1 | tee -a "$LOG"
echo "k0 done $(date -u +%FT%TZ)" | tee -a "$LOG"
