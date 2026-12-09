# H-pview v3 (Coder, 2026-12-08)

설계 14절 (c9472fd0) 이 v2 (2ebbd428, 통과) 뒤에 두 가지를 더했다. v2 와 v1 은 고치지 않는다. v3 는 v2 의 fit 을 그대로 돌리되, 주축 함수만 바꿔 끼운다.

| file | 하는 일 |
|---|---|
| `pm_pview_v3.py` | fit: v2 의 subspace2 를 아래 판으로 바꿔 부른다. 다른 명령은 v2 (그리고 v1) 로 넘긴다 |
| `run_pm_pview_v3.sh` | `run_pm_pview_v2.sh` 와 같은 사슬. pm_pview_v3 를 부르고 SHA256SUMS 셋을 확인한다 |
| `tests/test_pm_pview_v3.py` | 시험 (값을 찍지 않음) |

## 바뀐 것 (14절)

1. pass 한도: 먼저 v2 의 subspace2 를 pass 40 까지 돈다.
   - 멈추지 못하면 같은 법으로 처음부터 pass 80 까지 다시 돈다.
   - 그래도 못 멈추면 80 번째 pass 의 부분공간을 쓰고 converged = false 다.
   - 칸 이름 (passes, min_cos, max_ritz_change, converged) 은 v2 그대로다.
   - 더하는 칸: "extended" (80 까지 돌았으면 true), "pass_limits" [40, 80], 그리고 연장했을 때는 처음 run 의 기록 "first_run".
2. "explained_ratio": 64 Ritz 값의 합 (축마다 |X_c a_i|²) ÷ 중심화한 행 전체의 제곱합이다. 행을 한 번 더 읽어 낸다.
3. probe.json 과 q4.json 의 code_sha256 에 pm_pview_v3.py 가 더해진다.

## 시험

```
CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
  envs/dino_wm/bin/python results/ptc_mech/tests/test_pm_pview_v3.py
```

시험 2 는 한도를 작게 바꿔 (2, 40) 와 (2, 3) 으로 연장과 converged 를 보고, explained_ratio 가 정확한 값과 상대 1e-4 안인지 본다 (멈춤 규칙 cos 0.999 의 정밀도).
