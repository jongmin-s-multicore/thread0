# sand_sim PT-C-TF v2: V-pair 가 momentum_weight 의 값을 직접 본다 (Coder0, 2026-12-09)

Designer 의 부탁 (설계 38.1 "항과 무게는 PT-C 와 같다"). v1 (`SHA256SUMS_sand_train_tf` b9842521) 은 V 를 요청한 file 이라 고치지 않았다. 설명, 방법, 출력, 실행 조건은 `README_sand_train_tf.md` 와 같고, 아래만 다르다.

| file | 바뀐 것 |
|---|---|
| `sand_train_tf_v2.py` | `sand_train_tf.py` 를 고치지 않고 import 한다. V-pair 만 바꾼다 |
| `run_sand_train_tf_v2.sh` | v1 runner 와 같고 `sand_train_tf_v2.py` 를 부른다 |
| `tests/test_sand_train_tf_v2.py` | v1 의 시험을 v2 file 로 돌리고, momentum_weight 시험 (7) 을 더했다 |

- 다를 수 있는 key: arm, split_arm, row, code_sha256, 시각, card, host. momentum_weight 는 뺐다.
- momentum_weight 는 두 `config.json` 에 모두 있고 값이 같아야 통과한다. `v_pair.json` 에 두 값과 `momentum_weight_equal` 을 적는다.
- train, bench, info, V-tf 는 v1 의 code 가 돌아, `config.json` 의 code_sha256 에는 `sand_train_tf.py` 가 적힌다. v2 의 sha 는 `v_pair.json` 에 적힌다.

```
run_sand_train_tf_v2.sh <single|multi> [seed]
tmux new -d -s sand-ptctf-multi 'CUDA_VISIBLE_DEVICES=0 bash <root>/results/sand_sim/run_sand_train_tf_v2.sh multi 0 2>&1 | tee -a <log>'
```

host 에는 v1 의 `sand_train_tf.py` 도 있어야 한다.

## 시험

```
CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=10G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
  envs/dino_wm/bin/python results/sand_sim/tests/test_sand_train_tf_v2.py
```
