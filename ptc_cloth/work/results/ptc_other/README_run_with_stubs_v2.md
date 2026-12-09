# run_with_stubs v2: host 에 필요한 것과 PT-C 행의 시험 (Coder2, 2026-12-08)

`README_run_with_stubs.md` 와 그 묶음 (SHA256SUMS_run_with_stubs ccf7b635) 은 고치지 않았다. wrapper (`run_with_stubs.py`, `py_with_stubs.sh`) 도 그대로다. 이 판은 두 가지를 더한다.

1. host 에 놓아야 할 것 (Engineer 의 host0 사슬 시험, 다른 dataset 기록 28절).
2. host 확인 script `check_stub_chain.py` 와 PT-C 행의 시험 `tests/test_run_with_stubs_v2.py`. 앞 시험은 DINOWM 행만 견주었다.

## host 에 필요한 것

wrapper 는 gym, wandb, submitit, skimage, checkout 의 env 만 대신한다. 아래 file 은 wrapper 로 대신할 수 없으므로 host 에 있어야 한다.

| 무엇 | 자리 | 왜 필요한가 |
|---|---|---|
| le-wm-phyworld | `$LH_ROOT/le-wm-phyworld` (`phyworld/eval_phyworld.py` 포함) | PT-C 행의 `lc_eval.py` 가 맨 위에서 `import eval_phyworld` 를 한다. `lh_common.setup_paths()` 가 이 폴더와 그 `phyworld/` 를 sys.path 에 넣는다. 없으면 python 이 다른 `eval_phyworld.py` (예: `results/lab/fixed_token/eval_phyworld.py`) 를 집고, 그 안의 `datasets.phyworld_dset` import 에서 멈춘다 |
| LeHami | `$LH_ROOT/lehami` | `lh_common` 이 `$LH_ROOT/lehami/lehami/models` 를 path 에 넣고, `lc_eval` 이 `lehami.derivative` 를 import 한다 |
| DINOv2 hub cache | `$TORCH_HOME` | token 을 내는 encoder 가 torch.hub 의 DINOv2 를 읽는다. host 는 인터넷에서 받지 않으므로 cache 가 있어야 한다 |
| DINO-WM checkout | `FT_REPO_CLOTH` (runner 의 cwd) | `plan.py`, `repro/eval/*.py`, `datasets/` |

- import 순서에 기대는 곳이 하나 있다. `lh_common` 이 `$LH_ROOT/le-wm-phyworld` 를 sys.path 앞에 넣는데, 그 안의 `utils.py` 는 dino_wm env 에 없는 `stable_pretraining` 을 import 한다. 평가는 `plan` 을 먼저 import 해서 checkout 의 `utils` 가 먼저 잡히므로 멈추지 않는다. `check_stub_chain.py` 도 평가와 같은 순서로 import 한다. 이 순서는 wrapper 와 상관없고, 통과한 평가 code 에서도 같다.
- `LH_ROOT` 를 주지 않으면 `$DINO_WORK` 이 기본이다. host 의 작업 root 가 다르면 `LH_ROOT` 를 그 root 로 준다.
- host 에서는 평가 전에 `check_stub_chain.py` 를 shim 으로 한 번 돌린다. PT-C 행과 DINOWM 행이 import 하는 것을 모두 import 하고, `eval_phyworld` 가 `$LH_ROOT/le-wm-phyworld/phyworld/eval_phyworld.py` 인지, `lehami` 가 `$LH_ROOT/lehami` 에서 오는지, 다섯 이름이 모두 stub 인지 본다. 두 file 경로와 `check_stub_chain passed` 를 찍는다 (값은 찍지 않는다). 통과하지 않으면 exit 1 이고, 그때는 평가를 시작하지 않는다.

```
cd <checkout>; source repro/env.sh
PO_STUB_REAL_PY=<host 의 dino_wm python> LH_ROOT=<host 의 작업 root> <code root>/results/ptc_other/py_with_stubs.sh <code root>/results/ptc_other/check_stub_chain.py
```

## 시험

```
CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
  envs/dino_wm/bin/python results/ptc_other/tests/test_run_with_stubs_v2.py
```

1. sha256: 이 묶음 (`check_stub_chain.py`, 시험, 이 README), wrapper 묶음, 통과한 Push Sand 와 Pour Water 평가 묶음.
2. `check_stub_chain.py` 를 shim 으로 돌려 통과하는지, stub 을 쓰는 곳이 없는지. `LH_ROOT` 를 두 폴더가 없는 곳으로 주면 통과하지 않는지.
3. bit 비교 (seed 0 의 처음 weight 로 만든 가짜 PT-C run, `--eps 2`, CPU): `po_sand_eval.py` 와 `po_pour_eval.py` 의 `eval --row PTC --step 61170` 을 실제 python 과 shim 으로 돌린다. npz 의 모든 array 의 sha256 이 같고 meta 는 `seconds` 말고 같아야 한다.
