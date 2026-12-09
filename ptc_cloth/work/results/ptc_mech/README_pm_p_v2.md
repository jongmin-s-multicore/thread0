# PT-C mechanism: 후보 P v2 (Coder, 2026-12-08)

설계 52절은 V-rerun 의 통과 조건을 바꾼다. 통과한 `pm_p_roll.py` 와 `pm_p.py` (SHA256SUMS_pm_p da0dbe30) 는 고치지 않는다. 그 밖은 `README_pm_p.md` 그대로다.

| file | 하는 일 |
|---|---|
| `pm_p_v2.py` | vrerun2 (52절의 V-rerun), m1, m2, m3 (읽을 수 있는 행만), oracles (M3 를 돌릴 행) |
| `run_pm_p_v2.sh` | `run_pm_p.sh` 의 사슬에서 V-rerun 과 그 뒤를 바꾼 판 |
| `tests/test_pm_p_v2.py` | 시험 (값을 찍지 않음) |

## V-rerun (52절) → `runs/ptc_mech/p/v_rerun_v2.json`

행과 set 마다 같은 checkpoint 의 저장 평가와 견준다 (row 0–19, step 4–12).

1. token:
   - 저장 평가에 있는 token 칸과 다시 낸 rollout 의 같은 칸을 견준다. 칸은 둘이다.
     - `roll_mean`: 표준화를 되돌린 196 token 의 평균 (episode, 13, 384)
     - `video_tokens` 의 row 0: (13, 196, 384) float16, 저장된 set 만
   - token_rel_max = max|다시 − 저장| ÷ max|저장| 이고, 1e-2 이하면 passed1 이다.
   - 저장 칸이 없으면 token_skipped = true, passed1 = null 이다.
   - 저장 평가에는 rollout token 전체가 없다. one step 의 z1 은 오차의 값이지 token 이 아니라서 쓰지 않았다.
2. pixel:
   - (episode, step) 마다 r = |px − 저장 px| ÷ max(저장 px, 1) 이다.
   - r > 5e-2 인 칸이 없으면 passed2 다.
   - r > 1e-3 인 칸의 수와 비율, r 의 최대는 적기만 한다.
3. 판정에 쓰는 양:
   - g(k) = σ_g ln(px(k) ÷ px_pair(k)) 의 episode 평균을 step 마다 다시 낸 것과 저장 px 로 낸 것으로 견준다. σ_g 는 a010 만 +1 이다.
   - a420 은 u = −ln(Σpx ÷ Σpx_pair) ÷ d 도 견준다.
   - 차가 모두 절대 0.01 안이면 passed3 다.

- 행은 모든 set 이 2 와 3 을 넘으면 readable 이다. 1 만 넘지 못한 행은 쓰고, 그 사실을 기록에 남긴다.
- 적는 key:
  - set 마다: token_rel_max, token_source, token_skipped, passed1, px_rel_max, px_over_1e3, px_over_1e3_ratio, px_over_5e2, px_cells, g_mean_absdiff_max, u_absdiff, passed2, passed3.
  - row_summary 의 행마다: readable, passed1, passed2, passed3, token_rel_max, px_over_1e3, px_cells, card_stored, stored_file, stored_sha256.
  - 전체: readable_rows, unreadable_rows, passed (모든 행이 readable).

## M1–M3 (v2)

- pm_p 의 명령을 readable 행만으로 돌린다.
- json 에 더해지는 칸:
  - "seeds": 읽은 seed
  - "seeds_design": 29.1 의 seed
  - "unreadable": {행: "읽지 못함 (check: V-rerun)"}
  - "v_rerun": file 과 sha
- seed 가 하나도 읽히지 않는 행은 rows[행] = {"unreadable": …} 이다. 행 값은 읽은 seed 의 평균이다.
- M3 의 oracle 은 B_s1..3, M_s0..2, C_s0..2 가운데 readable 행만 돌린다.

## 시험

```
CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
  envs/dino_wm/bin/python results/ptc_mech/tests/test_pm_p_v2.py
```

- 시험 2 는 가짜 저장 평가로 세 조건의 경계를 본다: pixel 4.9e-2 와 5.1e-2, token 0.99e-2 와 1.01e-2, g(k) 0.0099 와 0.0101, 저장 token 없음.
- 시험 3 은 실제 행 둘을 작게 돌려 key 와, 읽지 못함 행의 처리를 본다.
