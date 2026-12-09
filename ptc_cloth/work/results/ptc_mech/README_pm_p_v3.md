# PT-C mechanism: 후보 P v3 (Coder, 2026-12-08)

설계 53절은 52절의 "행" 을 seed 단위로 읽는 v2 의 꼴을 받고, 가족 값의 규칙을 하나 더한다. 통과한 `pm_p_roll.py`, `pm_p.py` (da0dbe30), `pm_p_v2.py` (494f27f2) 는 고치지 않는다.

| file | 하는 일 |
|---|---|
| `pm_p_v3.py` | m1, m2, m3 (53절의 가족 규칙), oracles |
| `run_pm_p_v3.sh` | `run_pm_p_v2.sh` 의 사슬에서 m1–m3 을 v3 로 부르는 판. V-rerun 은 v2 의 vrerun2 다 |
| `tests/test_pm_p_v3.py` | 시험 (값을 찍지 않음) |

## 규칙 (53절)

- V-rerun 을 넘지 못한 seed 는 읽지 않는다 (v2 와 같음).
- B 와 C 는 읽힌 seed 가 둘 이상일 때만 가족 값을 낸다. 하나 이하면 rows[B 또는 C] = {"unreadable": "읽지 못함 (check: V-rerun)"} 이다. 읽힌 seed 하나의 값은 per_seed 와 m1_<row>.npz 에 남는다.
- 서술 행 (M 과 아홉 크기의 행) 은 읽힌 seed 가 하나 이상이면 가족 값을 낸다.

## json 의 칸 (v2 에 더함)

- "seeds": 읽힌 seed 다. per_seed 와 m1 의 npz 가 이 seed 에 있다. m3 는 가족 값에 든 seed 만 per_seed 에 있어서 "seeds_in_value" 와 같다.
- "seeds_in_value": 가족 값이 평균한 seed 다.
- "family_min_seeds": {"B": 2, "C": 2, "other": 1}

## 실행

```
tmux new -d -s pm-p 'DINO_WORK=$PWD bash results/ptc_mech/run_pm_p_v3.sh 2>&1 | tee -a runs/ptc_mech/p/run.log'
```

## 시험

```
CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
  envs/dino_wm/bin/python results/ptc_mech/tests/test_pm_p_v3.py
```
