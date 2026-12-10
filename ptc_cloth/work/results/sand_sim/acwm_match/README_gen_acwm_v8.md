# gen_acwm v8: 짝 20 episode 의 짝 차 비교 (Coder0, 2026-12-09)

Engineer 의 gen_acwm_v7 V (`sand_acwm.md` 19절) 와 Designer 의 부탁 (30.2 (가)) 에 따른다. v7 (da159c07) 은 V 를 요청한 file 이라 고치지 않았고 v8 이 v7 의 `contact_gate` 를 source 에서 세 곳만 바꿔 쓴다. contact_count.py (13e4fcb7, V 통과) 는 그대로다.

| file | 하는 일 |
|---|---|
| `gen_acwm_v8.py` | 짝 20 episode 의 비교를 짝 차로 하는 `contact_gate` (모드 `--contact_gate`) |
| `run_gen_acwm_v8.sh` | 러너: v7 과 같은 모드 (gen_acwm_v8.py 를 부름) |
| `run_scene_chain_v2.sh` | 열두 장면 사슬: 기본 러너가 `run_gen_acwm_v8.sh` (나머지는 run_scene_chain.sh) |
| `tests/test_gen_acwm_v8.py` | CPU 시험 |

## 바뀐 것

- 짝 20 (30.2 의 (가)): 같은 원본 episode 와 같은 action 이라 episode 마다 짝이다. E_c: d_i = (우리 접촉 episode 표시 0/1) − (원본의 표시), F_c: d_i = (우리 접촉 frame 비) − (원본의 비). 통과 = 평균(d_i) ≥ 0 이거나 |평균(d_i)| ≤ 2 × sd(d_i) / √n (n = 짝의 수, 20). 모의에서 실패한 episode 는 그 원본과 함께 짝에서 빠진다 (episode 마다 짝을 맞춤). `checks` 의 `paired20.compare` 에 pairs, mean_paired_diff, sd, tolerance, ours_mean, original_mean 이 있다.
- (나) 학습 양과 판정 양 (원본 1.0 배, 2.2 배 대비), C2, 입자 맞음 비, 종료 코드는 v7 그대로 (두 쪽 표준 오차의 합의 2 배).
- 결과에 `gen_acwm_v7_sha256` 이 더해진다.

## 시험

```
CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
  envs/dino_wm/bin/python results/sand_sim/acwm_match/tests/test_gen_acwm_v8.py
```
