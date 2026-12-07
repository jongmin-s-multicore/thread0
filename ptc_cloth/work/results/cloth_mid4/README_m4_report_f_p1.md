# cloth mid4 후속: Part 1 만의 report (Coder, 2026-12-07)

설계 16절 (design.md 73421077) 과 Lab 의 부탁 (2026-12-07) 에 따라, Part 1 (C 와 기준 B: H-big, H-mid4, 작은 쪽) 을 M 의 학습이 끝나기 전에 먼저 읽는 report 다. 이 file 은 새 run 의 값이 나오기 전에 썼다.

통과한 `m4_report_f.py` (`SHA256SUMS_m4_f` 0be3e41c) 와 `m4_report.py` 는 고치지 않고 import 한다.

| file | 하는 일 |
|---|---|
| `m4_report_f_p1.py` | `--part 1` (또는 `--rows C`) 로 C 와 B 만 읽는 report |
| `tests/test_m4_report_f_p1.py` | 시험 |

## 전체 report 와 다른 점

- 평가 file 은 C (`PTC_s<k>_e26..30.npz`) 와 기준 B (`dino_mid4.npz`, `.json`) 만 연다.
  - eval folder 에 M file (`M_s<k>_e<j>.npz`) 이 있어도 열지 않는다. 목록에도, `inputs_sha256` 에도 넣지 않는다.
  - GPU 0 의 chain 은 C1 과 M0 평가를 이어서 돌리므로, 기본 folder 에 M0 file 이 섞여 있을 수 있다.
- 값은 통과한 `m4_report_f.build` 로 낸다. 그 결과에서 `part1()` 이 Part 1 의 값만 골라 적는다:
  - gate: C 와 B 의 run-checkpoint;
  - 기준 seed;
  - C 의 행;
  - 크기마다 C 의 u, D_s, D_s_one 과 구간, B 의 값;
  - seed 마다 C 의 표시, H-big, H-mid4;
  - 4절의 문장 (크기마다, H-big, H-mid4).
- M 에 닿는 것 (D_way, D_form, H-share, 반대쪽, M 과의 ln E1) 은 적지 않는다.
- 5.4 의 논문 말은 비운다 (`paper_word` null, 16.4: Part 2 의 H-share 뒤에 정한다).
- V-complete 는 C 의 행만 본다. V-card 는 C 의 평가 file 과 B 를 보고, V-seed 기록도 C 의 것만 적는다. 13.1 의 확인 (C seed 0 이 통과한 report 와 같음) 과 입력 불변 확인은 전체 report 와 같다.

## Part 1 의 값이 전체 report 의 Part 1 과 같은 까닭

- 행마다 값은 그 행의 file 로만 낸다.
- bootstrap 의 뽑기는 크기마다 행보다 먼저 `default_rng(0)` 을 새로 열어 낸다 (13.1). 그래서 어느 행이 있는지에 따라 바뀌지 않는다.
- gate 는 run-checkpoint 마다 낸다. C 의 표시와 4절의 문장은 C 와 B 만 쓴다.
- 두 report 가 같은 `part1()` 함수로 고르므로, 시험 3 이 bit 같음을 직접 본다.

## 실행

```
CUDA_VISIBLE_DEVICES= python results/cloth_mid4/m4_report_f_p1.py --part 1
```

출력은 `runs/cloth_mid4/report_f_part1/m4f1_values.json` (`"part1"` 이 Part 1 의 값, 그 밖은 확인) 과 `m4f1_tables.md` 이다. 덮어쓰지 않는다.

## 시험

```
CUDA_VISIBLE_DEVICES= python3 results/lab/shared/coder/run_test_clean.py -- envs/dino_wm/bin/python -I results/cloth_mid4/tests/test_m4_report_f_p1.py
```

만든 eval folder 에는 통과한 C seed 0 file 을 C seed 1, 2 와 M 의 이름으로 link 해 둔다. 값은 출력하지 않고 같은지만 본다.

1. 통과한 file 이 바뀌지 않았다. sums.
2. C 와 B 만 있는 folder 에서 돌린다. 그다음 같은 folder 에 M seed 0 의 link 와 깨진 `M_s1_e26.npz` 를 넣고 다시 돌린다.
   - 두 출력은 "seconds" 말고 같다.
   - inputs 에 M 이 없다.
   - 깨진 file 을 열지 않았다 (실행이 통과한다).
   - V-complete 는 C 의 행만 보고 통과한다.
3. 깨진 file 을 뺀 folder 에서 통과한 `m4_report_f.py` (전체) 를 돌린다.
   - 그 값의 `part1()` 이 Part 1 report 의 "part1" 과 bit 같다.
   - 전체 report 는 M seed 0 을 읽었다. 그러니 같음이 빈 비교가 아니다.
4. 내용과 거절:
   - "part1" 에 M 의 key 가 없다.
   - 5.4 의 말은 비어 있고 16.4 가 적혀 있다.
   - 표에 H-share 의 줄이 없고, 5.4 의 줄은 비어 있다.
   - 13.1 이 통과한다.
   - `--rows C` 는 같은 값을 낸다.
   - `--part` 가 없거나 출력이 이미 있으면 거절한다.
