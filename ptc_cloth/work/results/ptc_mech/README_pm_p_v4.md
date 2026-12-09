# PT-C mechanism: 후보 P v4 (Coder, 2026-12-08)

P v2 가 11:27Z 에 V-rerun 단계에서 멈췄다. R-TF seed 2 의 저장 평가를 `runs/ptc_split/eval/` 에서 찾았지만 그 자리에는 file 이 없었다. recipe split 설계 16.1 에서 seed 2 의 판정 평가는 RTX 3090 에서 낸 `runs/ptc_split/eval_s2_rtx3090/` 의 file 이다.

v4 는 이 자리 하나만 바꾼다. `pm_p_roll.py`, `pm_p.py` (da0dbe30), `pm_p_v2.py` (494f27f2) 는 고치지 않는다.

| file | 하는 일 |
|---|---|
| `pm_p_v4.py` | vrerun2: pm_p_v2 의 stored_file 에서 RTF_s2 만 `eval_s2_rtx3090/PTTF_s2_e30.npz` 로 바꾼다. 출력은 v2 의 v_rerun_v2.json 에 "stored_override" 와 이 file 의 sha256 을 더한 것이다 |
| `run_pm_p_v4.sh` | `run_pm_p_v2.sh` 에서 V-rerun 만 pm_p_v4 로 부른다. m1, m2, m3, oracles 는 v2 그대로다 |
| `tests/test_pm_p_v4.py` | 시험 (값을 찍지 않음) |

- 다시 돌리면 끝난 단계 (V-accel, V-oracle, 17 행의 rollout) 는 건너뛴다. 멈춘 표시 `runs/ptc_mech/p/P_FAILED` 는 Hardware 가 옮기거나 지운다.
- 다른 16 행의 저장 평가 자리는 v2 와 같고, 시험이 모두 열리는지 본다.

```
tmux new -d -s pm-p 'DINO_WORK=$PWD bash results/ptc_mech/run_pm_p_v4.sh 2>&1 | tee -a runs/ptc_mech/p/run.log'
CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
  envs/dino_wm/bin/python results/ptc_mech/tests/test_pm_p_v4.py
```
