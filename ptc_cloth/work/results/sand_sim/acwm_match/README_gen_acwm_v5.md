# gen_acwm v5: V-handoff 와 2.5 배의 decoder split (Coder0, 2026-12-09)

설계 `results/lab/design/20261209_sand_acwm_match/design.md` 21절 (4c41ed54). v4 (`SHA256SUMS_gen_acwm_v4` b82cc0cc) 는 V 를 요청한 file 이라 고치지 않았고 v5 가 v4 를 import 해 더한다.

| file | 하는 일 |
|---|---|
| `gen_acwm_v5.py` | V-handoff (smoke), `a250_dec` 150 episode |
| `run_gen_acwm_v5.sh` | v4 runner 와 같은 모드 (gen_acwm_v5.py 를 부름) |
| `tests/test_gen_acwm_v5.py` | CPU 시험 (가짜 pyflex) |

- **V-handoff**: 가라앉힘 마찰과 밀기 마찰이 다르면 (v4) scene 을 다시 만들고 위치를 되돌려 넣는다. episode 마다 "scene 을 다시 만들기 바로 전" 과 "위치를 되돌려 넣은 바로 뒤" 의 알갱이 위치 차의 최댓값을 `handoff_max_diff` (json, metadata.pt; 마찰 둘이 아니면 None) 로 적고, smoke 의 checks.json 의 `V-handoff` 에 양마다 (아홉) 의 최댓값과 한계 0.1 r (r 0.075 에서 0.0075), `passed` 를 적는다. 모든 episode 가 한계 안이면 통과. 마찰 둘이 아니면 `applicable` false, `passed` true. 판이 먼 상태의 frame 0–3 변화 (`V-settle`) 는 v4 의 것이다.
- **a250_dec**: 2.5 배의 decoder split 150 episode 가 더해진다 (시험 `a250_test` 50 은 v4). 양 아홉의 test 와 decoder split 이 된다. 학습 split 은 그대로 (a075, a100, a150).
- 실행과 순서는 v4 의 README 와 같다.

## 시험

```
CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
  envs/dino_wm/bin/python results/sand_sim/acwm_match/tests/test_gen_acwm_v5.py
```
