# PT-C mechanism: F1 v2 (Coder, 2026-12-08)

설계 50절은 49절 1 (action 의 step) 을 바꾼다. 통과한 `pm_f1.py` (SHA256SUMS_pm_f1 6af3f7dc) 는 고치지 않는다. `pm_f1_v2.py` 가 그 module 을 불러 sample 의 action 입력과 출력 폴더만 바꾼다. 그 밖의 것 (data, PCA, SG, ridge, CV, R², bootstrap, 기록) 은 `README_pm_f1.md` 그대로다.

| file | 하는 일 |
|---|---|
| `pm_f1_v2.py` | pm_f1 의 episode_samples 를 v2 로 바꾸고 출력 폴더를 `runs/ptc_mech/f1_v2/` 로 둔다. 명령은 pm_f1 과 같다 (run, vsg, diff) |
| `run_pm_f1_v2.sh` | `run_pm_f1.sh` 와 같은 사슬. pm_f1_v2 를 부르고 두 SHA256SUMS 를 확인한다 |
| `tests/test_pm_f1_v2.py` | 시험 (값을 찍지 않음) |

## 바뀐 것 (50절)

- u (cloth) 는 frame k 의 sample 에 [step k − 1 의 action, step k 의 action] 을 붙인다.
  - step k − 1 은 raw 5k − 5 … 5k − 1 로 frame k 로 들어오는 step 이고, step k 는 raw 5k … 5k + 4 로 frame k 를 떠나는 step 이다.
  - 각 30 차원을 같은 action PCA (맞춤 episode 의 step 0–11, 49절 3) 의 8 성분으로 줄여 16 열이 된다.
- feature 수: cloth 는 (a) 424, (a′) 440, (b) 576 이다 (절편 포함 577). parabola 는 action 이 없어 152, 168, 304 그대로다.
- frame k = 2 … T−3 이라 step k − 1 ≥ 1 이 늘 있다.
- 출력은 `runs/ptc_mech/f1_v2/` 에 쓴다. v1 의 `runs/ptc_mech/f1/` 은 쓰지도 읽지도 않는다 (50절: v1 출력은 쓰지 않는다). v1 은 돌지 않았다.
- json 에 "u_rule", "u_columns" (cloth 16, parabola 0), "version" 이 더해진다. code_sha256 에는 pm_f1.py 와 pm_f1_v2.py 가 함께 들어간다. key, set 이름, 그 밖의 칸은 v1 과 같다.

## 시험

```
CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
  envs/dino_wm/bin/python results/ptc_mech/tests/test_pm_f1_v2.py
```
