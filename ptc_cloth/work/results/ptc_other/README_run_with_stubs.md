# remote host 평가의 import 대비책: run_with_stubs (Coder2, 2026-12-08)

host0 과 host4 의 dino_wm env 에는 gym, wandb, submitit, scikit-image 가 없다. Push Sand 와 Pour Water 평가가 부르는 `plan.py` 와 `repro/eval/eval_pour_water.py` 는 이것을 맨 위에서 import 한다. Hardware 가 사용자 허락을 받아 설치하기 전에 평가를 돌려야 할 때 이 wrapper 를 쓴다. 설치가 먼저 되면 쓰지 않는다. 부탁은 Lab (2026-12-08) 이 했다. 통과한 file 은 고치지 않았다.

| file | 하는 일 |
|---|---|
| `run_with_stubs.py` | 다섯 이름 (gym, wandb, submitit, skimage, checkout 의 env) 을 빈 stub 으로 두고 평가 script 를 그대로 부른다 |
| `py_with_stubs.sh` | runner 의 `PO_PY` 자리에 넣는 python. `.py` script 는 wrapper 로, `-c` 같은 다른 호출은 실제 python 으로 보낸다 |
| `tests/test_run_with_stubs.py` | 시험 (값을 찍지 않음) |

## 평가 경로에서 네 package 가 쓰이는지 (먼저 확인한 것)

| package | 어디서 import | 평가에서 불리는가 |
|---|---|---|
| gym | `plan.py` 맨 위, `env/__init__.py` (import 때 `register`), `env/venv.py` (type 표기) | 아니다. `plan.load_model` 은 torch 와 hydra 만 쓴다 |
| wandb | `plan.py` 맨 위 | 아니다. planning 함수 안에서만 쓴다 |
| submitit | `plan.py` 맨 위 | 아니다. planning job 을 내는 함수 안에서만 쓴다 |
| scikit-image | `eval_pour_water.py` 맨 위 (`structural_similarity`) | 아니다. `acwm_metrics` 의 SSIM 에서만 쓴다. Pour Water 평가가 부르는 `water_mask` (cv2 의 HSV), `band_count`, `to_u8`, `water_px_frame0` 은 쓰지 않는다 |

- checkout 의 `env` package 도 stub 으로 둔다. `env/__init__.py` 가 `env.pointmaze` 를 거쳐 d4rl 과 pybullet_envs 를 import 하고, 이 둘은 import 때 gym 을 깊게 쓴다 (`gym.__version__` 등). 평가 경로에서 `env` 를 import 하는 것은 `plan.py` (`from env.venv import SubprocVectorEnv`, planning 에만 씀) 뿐이다.
- 시험 3 이 위 내용을 실행으로 확인한다. stub 아래에서 `plan` 과 `eval_pour_water` 를 import 하면 stub 을 쓰는 곳이 하나도 없다.

## stub 의 규칙

- 다섯 이름과 그 아래의 module 은 모두 stub 이다. 실제 package 가 깔린 host 에서도 같다 (어느 host 에서나 같은 길).
- stub 의 속성은 stub class 다. `class X(gym.Env)` 처럼 상속할 수 있다.
- stub 을 쓰는 일 (호출, isinstance, issubclass, in, 반복, len, 첨자) 은 import 가 도는 동안에만 허용하고 기록한다.
- import 밖 (평가 자체) 에서 쓰면 바로 `StubUsed` 예외를 낸다. 누가 그 예외를 잡아도 run 은 exit 97 로 끝난다. 말없이 넘어가지 않는다.
- 끝에 stderr 로 한 줄 `run_with_stubs: ...` 를 쓴다 (stub 이 된 module 이름, import 때의 쓰임, 평가 중의 쓰임 수). `PO_STUB_LOG=<file.json>` 이면 json 으로도 남긴다.
- 한계: spawn 으로 띄운 process 에는 stub 이 없다 (DataLoader worker 의 기본인 fork 는 괜찮다). `importlib.metadata` 는 stub 을 모른다.

## 실행 (Hardware)

통과한 runner 는 그대로 쓰고 `PO_PY` 만 바꾼다.

```
PO_PY=<code root>/results/ptc_other/py_with_stubs.sh PO_STUB_REAL_PY=<host 의 dino_wm python> ... bash <code root>/results/ptc_other/run_po_sand_eval_v2.sh 0
```

- 나머지 환경 변수는 각 runner 의 README 와 같다.
- host 에는 `SHA256SUMS_run_with_stubs` 와 그 안의 file 넷을 둔다. `py_with_stubs.sh` 는 실행 권한이 있어야 한다.
- stub 이 평가 중에 불리면 그 script 는 exit 1 이나 97 로 끝나고, runner 는 `set -e` 로 멈춘다. 그때는 설치를 기다린다.

## 시험

```
CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
  envs/dino_wm/bin/python results/ptc_other/tests/test_run_with_stubs.py
```

1. sha256 과 bash -n.
2. 가짜 script 로 본 stub 규칙: import 때의 쓰임은 허용하고 기록한다. 평가 중의 호출은 예외를 내고, 잡혀도 exit 97 이다. isinstance 도 같다. script 의 exit code 는 그대로 나온다.
3. stub 아래의 `plan.load_model` 과 `eval_pour_water` import: 모두 stub 이고, d4rl 과 pybullet_envs 는 import 되지 않으며, stub 을 쓰는 곳이 없다.
4. shim: `-c` 는 stub 없이 실제 python 으로, script 는 wrapper 로 간다.
5. 이 machine 의 전체 env 와 bit 비교 (작은 입력, `--eps 2`, CPU): `po_sand_eval.py` 와 `po_pour_eval.py` 의 `eval --row DINOWM` 과 `vrepro` 를 실제 python 과 shim 으로 돌린다. npz 의 모든 array 의 sha256 이 같고, meta 와 vrepro json 은 `seconds` 와 시각 칸 말고 같아야 한다.
