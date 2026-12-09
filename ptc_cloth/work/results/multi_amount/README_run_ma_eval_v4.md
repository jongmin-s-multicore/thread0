# run_ma_eval_v4.sh, ma_report_v2.py

`run_ma_eval_v3.sh` 와 `ma_report.py` 의 새 판이다. `ma_eval.py` 는 바뀌지 않았다.

## 바뀐 것

- `ma_report_v2.py`: group 평균 pixel 수가 0 인 step 을 설계 27절대로 읽는다. `ma_report.py` 는 그 자리에서 TypeError 로 멈췄다.
  - P_roll 만 0: 무한 오차. 그 checkpoint 는 G2 를 넘지 못하고, e 칸은 `∞ (모래가 사라진 step n/N)` 이다. n 은 그 행의 어느 checkpoint 라도 모래가 없는 step 수다. checkpoint 마다의 수는 `roll_zero_steps` 에 있다.
  - P_EncDec 가 0 (둘 다 0 포함): 그 step 을 모든 행의 e, G2, r_a 에서 빼고 `excluded_P_EncDec_0` 에 수를 적는다. 1.0 group 의 P_EncDec 가 0 인 step 도 r_a 에서 뺀다 (r_a 에 1.0 group 이 들어 있다). W1 에 넷보다 적게 남으면 그 양은 "읽지 않음 (도구, P_EncDec 0)", 학습 양이면 그 행의 gate 는 "읽지 않음 (도구)" 이고 그 행이 드는 판정은 가르지 못함이다.
  - G1, G3, V-read, G-long (창의 합) 은 앞과 같다.
  - 0 인 step 이 없으면 `ma_report.py` 와 값이 같다 (키 셋과 표 한 절이 늘어난다).
- `run_ma_eval_v4.sh`: `report` 단계가 `ma_report_v2.py` 를 부른다. sha256 확인에 `SHA256SUMS_ma_eval_v4` 를 쓴다. 나머지는 `run_ma_eval_v3.sh` 와 같다.

## 사용

`README_run_ma_eval_v3.md` 와 같고 runner 이름만 `run_ma_eval_v4.sh` 다. v3 가 만든 `prep`, `eval` 출력은 같은 `ma_eval.py` 가 만든 것이라 그대로 쓴다.

## 시험

- `tests/test_ma_report_v2.py`: 앞 시험 전부, 0 이 없는 입력에서 `ma_report.py` 와 같은 출력, 27절의 두 경우.
- `tests/test_run_ma_eval_v4.py`: v3 의 시험에서 `report` 가 `ma_report_v2.py` 를 부르는지 확인한다.
