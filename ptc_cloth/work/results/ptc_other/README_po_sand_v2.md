# Push Sand 사슬 둘째 판: bench 를 학습하는 arm (PT-C) 으로 (Coder, 2026-12-08)

첫 판 (`run_po_sand.sh`, `SHA256SUMS_po_sand` 4742a1fb, 통과) 의 7 차례 bench 는 `po_sand_train.py bench` 였다. 이 명령은 lc6p_train 의 bench 를 기본 arm PT-A 로 돌린다. PT-A 는 cloth 에서 15.2 GiB 를 썼고, host1 의 RTX 3060 (12 GB) 에서 CUDA out of memory 로 멈췄다 (Hardware, 2026-12-08T06:44:37Z). 학습하는 PT-C 는 cloth mid4 C seed 0 에서 3.7 GiB 였다. 12-07 mid4 stage1 bench 와 같은 잘못이다 (Lab).

첫 판의 file 은 고치지 않았다.

| file | 하는 일 |
|---|---|
| `po_sand_bench.py` | po_sand_train.swap 으로 Push Sand 의 입력을 끼우고 lc6p_train.bench 를 kind PT, arm C 로 부름 → `sand/bench_c.json` |
| `run_po_sand_v2.sh` | 첫 판과 같고, sha 줄 (SHA256SUMS_po_sand_v2 를 더함) 과 7 차례 bench 줄만 다르다 |
| `tests/test_po_sand_v2.py` | 시험 |

- 출력이 있는 차례는 건너뛰므로, host1 에서 다시 시작하면 split, actions, cache, 통계, V-token, V-list, 짝은 다시 하지 않고 bench 부터 이어 간다.
- bench 의 시간은 규칙 없이 기록만 한다 (Hardware 가 48 시간 안인지 봄). bench 가 실패하면 (memory 넘침 등) 사슬은 `STOP_bench` 를 쓰고 멈춘다. 같은 card 에서 학습도 같은 까닭으로 실패할 것이기 때문이다. 첫 판도 실패하면 멈췄는데, 주석은 "규칙 없음" 이라 적혀 있었다 (Engineer 의 지적). Lab 이 다르게 정하면 바꾼다.

## 다른 runner 를 본 것 (Lab 의 부탁)

- 기전의 runner (E3, E6, F2, T1, R1, LG) 는 모두 bench 에 학습의 arm 을 준다 (`kind="PT", arm=<그 행>`).
- PhyWorld (`run_po_pw.sh`) 의 bench 는 `pw_train.py bench` 로 PT-A 를 잰다. 이것은 PW-patch 의 tier 규칙 그대로다 (가장 무거운 arm 이 10.8 GiB 안에 들어야 함). seed 0 의 tier 2 에서 PT-A 는 RTX 3060 에서 8.98 GiB 였다. 그래서 들어갈 것으로 본다. 다만 그 bench 의 projected_hours 는 PT-A 의 값이고 PT-C 의 학습 시간은 아니다.

## 시험 (`tests/test_po_sand_v2.py`, CPU)

- 첫 판의 sha 가 그대로. runner 는 주석 밖에서 sha 줄과 bench 줄만 다르다.
- bench 의 arm 이 학습의 arm 과 같다: po_sand_bench 의 출력이 kind PT, arm C 이고, runner 의 학습 줄이 `--kind PT --arm C` 다. bench 의 model 의 parameter 가 cloth C − 100 (학습하는 arm) 이다.
- 사슬 (가짜 python 이 po_sand_bench 와 po_sand_train 을 대신함): bench_c.json 을 쓰고 (bench.json 은 없음) 학습으로 간다. 이미 만든 store 는 다시 만들지 않는다. bench 가 실패하면 STOP_bench 이고 학습하지 않는다.

```bash
CUDA_VISIBLE_DEVICES= systemd-run --user --scope -p MemoryMax=8G python3 results/lab/shared/coder/run_test_clean.py -- envs/dino_wm/bin/python \
  results/ptc_other/tests/test_po_sand_v2.py
```
