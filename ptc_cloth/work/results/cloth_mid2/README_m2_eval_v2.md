# cloth mid2: report 2 판 (Coder, 2026-12-07)

Engineer 의 짚음 (cloth 후속 기록 29절) 과 설계 18절 (9ff023a9) 에 따라 report 만 새로 쓴 판이다. 1 판 (`README_m2_eval.md`, `SHA256SUMS_m2_eval` 5391fe68) 의 file 은 고치지 않았다. merge, 평가, 영상은 1 판 그대로다. 이 file 은 mid2 의 값이 나오기 전에 썼다.

| file | 하는 일 |
|---|---|
| `m2_report_v2.py` | 1 판의 report 를 import 하고, part B 에 gate, 18.4 의 처리, V-same-set 을 더한 report |
| `run_m2_eval_v2.sh` | 1 판과 같고 report 단계만 `m2_report_v2.py` 를 부른다 |
| `tests/test_m2_eval_v2.py` | 시험 |

## 1 판과 다른 곳

1. 조건마다의 gate (18.1, 18.4). 조건마다 그 설계의 도구로 다시 낸다.
   - 아홉: LC6-patch 의 gate 다 (`lc6p_report.dec_parts`, `lc6p_stage0.rows` 와 `lc_analyze.in_range_gate`, 통과한 file).
     - gate 를 넘은 run-checkpoint 만 행의 값에 쓴다.
     - 행은 run-checkpoint 가 모두 넘을 때 넘는다 (LC6-patch 의 규칙: DINO-WM 열, PT-C seed 0 다섯).
   - 넷: Part 1 의 gate 다 (`m4_report.in_range`, mid4 의 표).
     - 기준 B 는 run-checkpoint 가 모두 넘는 seed 다. 1 판처럼 seed 1–3 을 박지 않고 이 규칙으로 고른다. seed 1–3 과 같은지도 적는다.
     - C seed 0 은 다섯 가운데 넷 이상이다.
   - 둘: part A 의 C-mid2 와 B-mid2 다.
2. 행이 gate 를 넘지 못한 조건 (18.4):
   - 그 조건의 Δg 에 "(<행> 이 gate 를 넘지 못함)" 을 붙인다.
   - rollout 의 적는 말은 "적는 말 없음 (<조건> 조건의 행이 gate 를 넘지 못함)" 이다. 세 조건 모두 같은 규칙이다.
3. 적는 말은 rollout 에만 쓴다. one step 은 값과 구간만 적는다 (18.5).
4. 부호는 점 값의 부호다. 0 은 어느 쪽에도 넣지 않고 "0" 으로 적는다 (18.6).
5. V-same-set (18.2): 조건 file 마다 행의 차례가 counts.npz 의 episode 차례인지를 어떻게 아는지 적는다.
   - dino_mid4, dino_mid2: 저장된 `names/<set>` 이 counts 와 같다.
   - PT-C 의 평가 file (LC6-patch, mid4, mid2; 모두 lc6p_eval):
     - meta 의 `names_equal` 이 set 마다 참이다 (counts.npz = token index = eval_sets.h5).
     - `max_eps` 가 0 이고, 행 수가 episode 수다.
     - lc6p_eval 은 counts.npz 의 이름 차례로 돈다.
   - dino_c4.npz: 이름이 저장되어 있지 않다.
     - lc6p_dino_eval 이 counts.npz 의 이름 차례로 돈다는 code 의 규칙과, json 의 `max_eps` 0, 행 수로만 안다.
     - 그래서 "rule_only" 로 적는다.
   - px/real 과 P_EncDec 는 모든 조건이 같은 counts.npz 와 vread.npz 를 쓰므로 같고, Δg 에서 지워진다.

## 실행

`bash run_m2_eval_v2.sh <merge|eval|report|videos>`. 차례와 card 규칙은 1 판과 같다.

## 시험

```
CUDA_VISIBLE_DEVICES= python3 results/lab/shared/coder/run_test_clean.py -- envs/dino_wm/bin/python -I results/cloth_mid2/tests/test_m2_eval_v2.py
```

1 판의 시험 (`tests/test_m2_eval.py`) 이 바뀌지 않은 file 을 본다.

1. 1 판의 file 이 바뀌지 않았다. bash -n. sums.
2. 만든 eval folder 로 report 를 돌린다.
   - 아홉의 gate 가 run-checkpoint 마다 있고, 넷의 기준 seed 가 통과한 m4_values.json 의 것 ([1, 2, 3]) 과 같다.
   - 넷의 두 행 g 점이 m4_values 와 같고, 둘의 PT-C g 구간이 넷의 것과 같다.
   - 4.2 배의 Δg 구간이 따로 짠 셈과 같다.
   - 적는 말은 rollout 에만 있고, 진짜 file 로 V-same-set 이 통과한다.
3. 18.4 를 본다.
   - 한 조건의 행이 넘지 못하면 note 가 붙고 적는 말이 없으며, 값은 그대로다.
   - 아홉의 gate 를 넘지 못한 run-checkpoint 는 행에서 빠진다 (`groups` 를 진짜 file 로 부름).
4. 18.6 의 부호 규칙과 17.5 의 말을 본다.
5. 작은 가짜 file 로 V-same-set 이 실패하는지 본다: 이름 차례가 다르거나, names_equal 이 거짓일 때.
6. run_m2_eval_v2.sh 의 report 단계가 v2 를 부르고, v2 file 이 바뀌면 거절한다.
