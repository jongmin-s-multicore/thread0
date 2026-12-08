# PT-C mechanism: 바깥 runner v2 (Coder, 2026-12-08)

`run_pm_outside.sh` 와 `pm_outside.py` (SHA256SUMS_pm_outside 46e27070, Engineer V 통과) 를 고치지 않고 셋을 더한다. 설명은 `README_pm_outside.md` 에 있고, 여기에는 바뀐 것만 적는다. 바깥은 `run_pm_outside_v2.sh` 를 쓴다.

| file | 하는 일 |
|---|---|
| `pm_outside_v2.py` | csha, f2cdev, vback (F2c 의 c.json 확인 더함). 그 밖의 명령은 `pm_outside.py` 의 main 으로 넘긴다 |
| `pm_f2c_v2.py` | F2c 의 bench. `pm_f2c.py bench` 에 마지막 step 의 loss 항과 grad norm 을 더해 적는다 |
| `run_pm_outside_v2.sh` | `run_pm_outside.sh` 에 아래 세 가지를 바꾼 사슬 |
| `tests/test_pm_outside_v2.py` | 시험 (값을 찍지 않음) |

## 바뀐 것

1. F2c 의 c.json (Engineer, V 의 지적).
   - 바깥: runner 가 `outside_refs/f2c_c.json` 을 `runs/ptc_mech/f2c_s0/c.json` 으로 복사한 뒤, F2c 의 모든 단계 전에 `pm_outside_v2.py csha` 로 그 sha256 을 `inputs.json` 과 견준다. 다르면 OUT_FAILED (단계 2) 로 멈춘다.
   - 이 머신: `pm_outside_v2.py vback --row F2c` 는 `pm_outside.py vback` 의 확인에 하나를 더한다. 돌아온 config.json 의 `c_file.sha256` 이 이 머신의 `runs/ptc_mech/f2c_s0/c.json` (e4ac24ab) 의 sha256 과 같아야 한다. 기록의 key 는 `c_file_sha256_equal`, `c_file_sha256_expected` 이고, `passed` 는 둘 다 맞을 때만 참이다. 다른 행의 vback 은 `pm_outside.py` 의 것과 같다.
2. V-bench 기록 (설계 47절, Designer).
   - F2c 의 bench 는 `pm_f2c_v2.py bench` 로 한다. `lc6p_train.bench` 의 `finite` 는 마지막 `step_fn` 의 vector (LOG_KEYS 의 loss 항과 grad norm) 에서 구한다. `pm_f2c_v2.py` 는 그 vector 를 `last_step` 에 적는다 (nan, inf 는 문자열). bench 중에 다른 값을 읽지 않으므로 step 시간은 `pm_f2c.py bench` 와 같다.
   - `pm_outside_v2.py f2cdev` 가 시도한 bench 들로 `runs/ptc_mech/f2c_s0/f2c_vbench.json` 을 쓴다 (`f2b_diag_rule.json` 옆). 칸은 다음과 같다.
     - `diagnosis_devices`
     - `diagnosis_bench`: file, devices, finite, lambda_held, steps, last_step
     - `added_device`: 3 또는 null
     - `added_bench`: 같은 꼴 또는 null
     - `devices`: 쓸 장치, 못 쓰면 null
     - `skipped`
     - `rule_line_37_2`: 37.2 의 V-bench 규칙 줄
   - 장치 3 을 더하지 않았을 때도 진단 장치의 bench 의 유한 여부가 이 file 에 있다.
3. `devices.json` (Analyst).
   - 꼴은 `{"devices": [...]}` 또는 `{"skipped": true}` 에 아래 칸을 더한 것이다.
     - `"why"`: 끝에 "see f2c_vbench.json" 이 붙는다.
     - `"record": "f2c_vbench.json"`
     - `"attempts": [{"devices", "finite", "bench"}]`: 시도한 차례대로이고, bench 는 file 이름이다.
   - 둘째 bench 는 첫째가 유한하지 않고 진단 장치가 1,2 일 때만 한다 (1,2,3). f2cdev 는 이 차례가 아닌 bench 목록을 받지 않는다.

## 이 머신의 `run_pm_f2c.sh`

통과 file (SHA256SUMS_pm_f2c d449eaa7) 이라 고치지 않았다. F2c 는 44.2 대로 바깥에서만 학습한다. 이 머신에서 F2c 를 돌리게 되면 같은 기록을 쓰는 `run_pm_f2c_v2.sh` 를 따로 만든다.

## 시험

```
CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
  envs/dino_wm/bin/python results/ptc_mech/tests/test_pm_outside_v2.py
```

시험 5b 는 mid4 data 로 CPU bench 를 2 step 한다 (batch 2, worker 0). 기록의 key 만 본다.
