# PT-C mechanism: teacher-forcing 행의 평가 둘째 판 (Coder, 2026-12-08)

`pm_tf_eval.py` (통과, `SHA256SUMS_pm_tf_eval`) 의 둘째 판이다. 고친 것은 하나다 (Engineer 와 Lab, 2026-12-08). 첫 판의 file 은 고치지 않았다.

- 첫 판은 바깥 E5 ("E5", "out") 의 slim 을 `runs/ptc_mech/e5_mm/cloth_sim_slim_h4.pt` 에서 찾았다. 그 폴더는 이 머신에서 memmap E5 가 돌았을 때만 생기는데, 돌지 않았다. 그래서 `build --row E5 --version out` 이 멈췄다.
- 둘째 판은 이 머신의 E5 slim `runs/ptc_mech/e5_train/cloth_sim_slim_h4.pt` 를 쓴다. Engineer 가 20.3 의 strict load 와 initref 에 쓴 file 이다.
- 바깥 E5 를 쓰는 명령은 그 slim 이 있고 sha256 이 `SLIM_SHA256` (9633a3ae…) 일 때만 돈다. 아니면 멈춘다. 경로는 `PM_TF_E5_OUT_SLIM` 으로 바꿀 수 있다.
- 다른 행과 판 (E5 mm, E4 local), 명령, 인자, 출력은 첫 판 그대로다.

| file | 하는 일 |
|---|---|
| `pm_tf_eval_v2.py` | pm_tf_eval 을 import 하고 ("E5", "out") 의 slim 과 그 확인만 바꿈 |
| `run_pm_tf_eval_v2.sh` | run_pm_tf_eval.sh 에서 file 이름과 sha 줄 (SHA256SUMS_pm_tf_eval_v2 를 더함) 만 다름 |
| `tests/test_pm_tf_eval_v2.py` | 시험 (값을 찍지 않음) |

바깥 E5 의 실행 (Hardware): states 는 `runs/ptc_mech/outside/E5/` (`--states_dir`) 이고, e5_choice.json 은 Engineer 가 쓴 것 (chosen out) 이다.

```bash
bash $DINO_WORK/results/ptc_mech/run_pm_tf_eval_v2.sh <stage> E5 out $DINO_WORK/runs/ptc_mech/outside/E5   # 첫 판과 같은 인자
```

시험:

```bash
CUDA_VISIBLE_DEVICES= systemd-run --user --scope -p MemoryMax=8G python3 results/lab/shared/coder/run_test_clean.py -- envs/dino_wm/bin/python \
  results/ptc_mech/tests/test_pm_tf_eval_v2.py
```
