# H-pview v2 (Coder, 2026-12-08)

`pm_pview.py` (SHA256SUMS_pm_pview ed5f0dd5) 는 Engineer V 를 넘지 못했다 (기록 `results/lab/shared/engineer/20261208_ptc_pview.md` 5절). 마지막 pass 에서 B = Q_oldᵀZ 의 고유벡터를 새 Q 에 곱해서, 낸 축이 PCA 주축이 아니었다. 그 file 은 고치지 않는다. v2 는 그 file 의 함수를 모두 불러 쓰고, fit 만 다시 쓴다. prep, roll, video 는 v1 의 명령이다.

| file | 하는 일 |
|---|---|
| `pm_pview_v2.py` | subspace2 (주축), fit (아래 넷을 바꾼 판). 다른 명령은 pm_pview.py 로 넘긴다 |
| `run_pm_pview_v2.sh` | `run_pm_pview.sh` 와 같은 사슬. pm_pview_v2 를 부르고 SHA256SUMS 둘을 확인한다 |
| `tests/test_pm_pview_v2.py` | 시험 (값을 찍지 않음) |

## 바뀐 것

1. 주축 (subspace2): 같은 기준에서 Rayleigh–Ritz 를 한다.
   - pass 마다 다음을 한다.
     - data 에서 Z = CQ 를 낸다.
     - B = QᵀZ 의 Ritz 쌍을 구한다.
     - axes = Q @ (B 의 위 64 고유벡터) 다.
     - 그다음 Q ← qr(Z) 다.
   - vector 128 개로, default_rng(0) 에서 시작한다.
   - 멈춤 규칙 (값 전에 정함): 연속 두 pass 의 64 축 부분공간 사이 주각의 가장 작은 cos ≥ 0.999 이고, Ritz 값마다 상대 변화 ≤ 1e-3 이다.
   - pass 상한은 40 이다. 넘으면 converged = false 로 적는다.
   - 기록하는 값: pass 수, 가장 작은 cos, 가장 큰 Ritz 변화, converged, 행 수.
2. 주축과 τ 도 probe 와 같이 px ≥ 6 인 맞춤 frame 만 쓴다 (설계 2). 뺀 수를 "excluded" 와 q4.json 의 tau_frames_excluded_px 에 적는다.
3. 남은 행의 q 와 p 를 float32 로 한 번 `data_ssd/ptc_pview/rows_q.npy`, `rows_p.npy` 에 쓰고, pass 마다 1,000 행씩 읽는다. 행은 v1 이 셈한 것과 같고, 읽는 법만 바뀐다. 각 약 6 GB 다.
4. code_sha256 에 pm_pview.py 와 pm_pview_v2.py 가 함께 들어간다.

- key 와 file 은 v1 그대로다.
- Engineer 의 기록: 고치지 않은 판은 정확한 PCA 64 축과의 가장 작은 cos 가 0.20 이었다. 기준을 맞춰도 6 pass 로는 0.16 이라 수렴 규칙이 필요하다.

## 시험

```
CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
  envs/dino_wm/bin/python results/ptc_mech/tests/test_pm_pview_v2.py
```

시험 2 는 합성 자료 (3,000 × 600, 천천히 줄어드는 spectrum 0.995^i) 로 다음을 본다.

- subspace2 가 정확한 PCA 와 가장 작은 cos 0.999 이상인지.
- v1 의 subspace 는 같은 자료에서 0.9 아래인지 (확인이 실패할 수 있는지).
