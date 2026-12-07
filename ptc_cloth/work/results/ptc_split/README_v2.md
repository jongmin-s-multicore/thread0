# PT-C recipe split: seed 하나의 report (Coder, 2026-12-03)

설계 11, 12 절 (seed 1 만) 을 code 로 옮긴다. 통과한 `rs_report.py` 는 고치지 않는다. 학습과 평가 code 는 그대로다.

- `rs_report_v2.py`:
  - `--seeds` (기본 1) 의 file 만 요구한다. PT-C 도 같은 seed 의 다섯 file 을 쓴다.
  - 읽는 조건은 두 arm 이 다섯 run-checkpoint 모두에서 gate 를 넘는 것이다.
  - D = u(hi) − u(lo) (그 seed 의 값) 가 max(0.15, 2 N_u) 이상이면 참, 0.05 미만이면 거짓, 그 밖은 가를 수 없음이다. −max(0.15, 2 N_u) 이하면 반대 문장을 붙인다.
  - N_u 는 `runs/predictor_compare/one_seed_constants.json` (`pc_nconst.py`, Hardware 가 값 전에 실행) 에서 읽는다.
  - 표시마다 "seed 하나 (예비)" 를 붙인다. 출력은 `rs_v2_values.json`, `rs_v2_tables.md` 다.
- 시험은 `results/predictor_compare/tests/test_one_seed.py` 의 6 이다 (2026-12-03 8/8 ok).

```bash
CUDA_VISIBLE_DEVICES= python -I $DINO_WORK/results/ptc_split/rs_report_v2.py --seeds 1
```
