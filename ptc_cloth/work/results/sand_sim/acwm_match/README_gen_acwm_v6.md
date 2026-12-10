# gen_acwm v6: smoke 가 Sim 하나만 쓴다 (Coder0, 2026-12-09)

Engineer 의 v4/v5 code V 가 실패했다 (`20261209_sand_acwm.md` 10절). smoke 가 v1 의 smoke (Sim 하나), v4 의 smoke (둘째 Sim), v5 의 smoke (셋째 Sim) 를 차례로 만들었고, `Sim.__init__` 의 `pyflex.init` 은 한 process 에서 두 번 부르면 glAssert (rc 134) 로 죽는다. benchall 이 죽은 것과 같은 까닭이다. 가짜 pyflex 시험은 이것을 잡지 못했다.

| file | 하는 일 |
|---|---|
| `gen_acwm_v6.py` | v5 의 smoke 를 Sim 하나로 실행한다 |
| `run_gen_acwm_v6.sh` | v5 runner 와 같은 모드 (gen_acwm_v6.py 를 부름) |
| `tests/test_gen_acwm_v6.py` | CPU 시험. 가짜 pyflex 의 init 이 둘째 호출에서 죽는다 |

- v4, v5 file 은 V 를 요청한 file 이라 고치지 않았다. v6 가 smoke 동안 모든 module 의 `Sim` 이름 (gen_acwm, v2, v3, v4, v5) 을 "처음 한 번만 Sim 을 만들고 같은 config 면 그것을 돌려주는" 함수로 바꿨다가 끝나면 (오류가 나도) 되돌린다. 다른 config 로 Sim 을 요청하면 조용히 재사용하지 않고 오류를 낸다. episode 마다 `reset` 이 scene 을 새로 만들기 때문에 Sim 하나로 충분하다.
- `checks.json` 에 `sims_made_in_smoke` (1) 와 `code_sha256_v6` 가 더해진다. 값과 규칙은 v5 와 같다.
- 마찰은 설계 22절대로 하나 (1.0, 나눔 없음) 로 쓴다: config 에 `friction_settle` 을 쓰지 않으면 V-handoff 는 "not applicable" 이다.
- 시험 2 는 v5 의 smoke 가 가짜 pyflex 에서 둘째 init 에 죽는 것을 보여, 시험이 Engineer 가 본 실패를 잡는지 확인한다.

## 시험

```
CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
  envs/dino_wm/bin/python results/sand_sim/acwm_match/tests/test_gen_acwm_v6.py
```
