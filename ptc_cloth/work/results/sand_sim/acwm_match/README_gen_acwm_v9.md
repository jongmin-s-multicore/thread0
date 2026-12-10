# gen_acwm v9: 짝 20 episode 의 빠진 번호 기록과 안정성 경고 (Coder0, 2026-12-09)

gen_acwm_v8 (SHA256SUMS_gen_acwm_v8 ada23765, 앞 세션에서 V 요청한 file 이라 고치지 않음) 에 Designer 의 추가 요청 (30.2 (가)) 을 더한다.

| file | 하는 일 |
|---|---|
| `gen_acwm_v9.py` | v8 의 짝 차 비교 (`paired_compare`) 를 그대로 쓰고, 빠진 짝 기록과 n < 18 경고를 더한 `contact_gate` |
| `run_gen_acwm_v9.sh` | 러너: v8 과 같은 모드 (`gen_acwm_v9.py` 를 부름) |
| `run_scene_chain_v3.sh` | 열두 장면 사슬: 기본 러너가 `run_gen_acwm_v9.sh` 이고, 남은 짝이 18 아래이면 `WARN_paired20_n_below_18` 를 씀 (멈추지는 않음) |
| `tests/test_gen_acwm_v9.py` | `gen_acwm_v9` 의 CPU 시험 |
| `tests/test_scene_chain_v3.py` | `run_scene_chain_v3.sh` 의 CPU 시험 |

## 바뀐 것 (v7 → v8 → v9)

- 짝 20 비교 (v8, `paired_compare`): 같은 원본 episode 와 같은 action 이라 episode 마다 짝 차 `d_i` 를 구한다 (`E_c` 는 0/1 표시의 차, `F_c` 는 접촉 frame 비의 차). `평균(d_i) >= 0` 이거나 `|평균(d_i)| <= 2 * sd(d_i) / sqrt(n)` 이면 통과한다 (`ddof=1`). 모의에서 실패한 episode 는 그 원본과 함께 짝에서 뺀다.
- 빠진 짝 기록과 경고 (v9): `contact_gate.json` 의 `paired20` 에 `n_kept` (남은 짝 수), `dropped_episodes` (빠진 원본 episode 번호 목록), `stability_warning_n_below_18` (`n_kept < 18`, 즉 셋 이상 빠짐) 을 적고, `n_kept < 18` 이면 표준 출력에 `WARNING` 줄을 찍는다. 사슬 (`run_scene_chain_v3.sh`) 도 장면 폴더에 `WARN_paired20_n_below_18` 를 남기고 `scene.json` 에 `paired20_n_kept` 를 적되, 고름에서 빼지는 않는다 (Lab 과 Designer 에게 알림).
- (나) 학습 양·판정 양 비교 (두 쪽 표준 오차 합의 2 배), C2, 입자 맞음 비, 종료 코드는 v7 그대로다.

## 시험

```
CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
  envs/dino_wm/bin/python results/sand_sim/acwm_match/tests/test_gen_acwm_v9.py
CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=6G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
  python3 results/sand_sim/acwm_match/tests/test_scene_chain_v3.py
```
