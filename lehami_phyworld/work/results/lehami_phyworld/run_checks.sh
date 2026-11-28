#!/usr/bin/env bash
# LH-P: the CPU checks that need no training (about 1 minute): (a) (b) (c) and the loss copy, the data path, the eval frame bookkeeping, the report code.
#   bash results/lehami_phyworld/run_checks.sh
# The 300-step smoke runs (d), the 8-video evaluation (e) and the LeWM re-evaluation (f) are in README_code.md, section 4.
set -uo pipefail
ROOT=${LH_ROOT:-$DINO_WORK}
PY=$ROOT/le-wm/.venv/bin/python
CODE=$ROOT/results/lehami_phyworld
rc=0
for t in test_lehami_structure test_lehami_data test_lehami_eval test_lehami_report; do
  echo "=== $t"
  OMP_NUM_THREADS=${LH_THREADS:-8} $PY -I "$CODE/$t.py" 2>&1 | grep -v "INFO\|lance\|fork\|warn" | tail -${LH_TAIL:-400}
  [ "${PIPESTATUS[0]}" -eq 0 ] || rc=1
done
[ $rc -eq 0 ] && echo "ALL CHECKS PASSED" || echo "SOME CHECK FAILED"
exit $rc
