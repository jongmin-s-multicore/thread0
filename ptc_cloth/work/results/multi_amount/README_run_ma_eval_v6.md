# run_ma_eval_v6.sh, ma_report_v4.py

`run_ma_eval_v3.sh` 와 `ma_report.py` 의 새 판이다. `ma_eval.py` 는 바뀌지 않았다.

## 바뀐 것

- `ma_report_v2.py`: group 평균 pixel 수가 0 인 step 을 설계 27절대로 읽는다. `ma_report.py` 는 그 자리에서 TypeError 로 멈췄다.
  - P_roll 만 0: 무한 오차. 그 checkpoint 는 G2 를 넘지 못하고, e 칸은 `∞ (모래가 사라진 step n/N)` 이다. n 은 그 행의 어느 checkpoint 라도 모래가 없는 step 수다. checkpoint 마다의 수는 `roll_zero_steps` 에 있다.
  - P_EncDec 가 0 (둘 다 0 포함): 그 step 을 모든 행의 e, G2, r_a 에서 빼고 `excluded_P_EncDec_0` 에 수를 적는다. 1.0 group 의 P_EncDec 가 0 인 step 도 r_a 에서 뺀다 (r_a 에 1.0 group 이 들어 있다). W1 에 넷보다 적게 남으면 그 양은 "읽지 않음 (도구, P_EncDec 0)", 학습 양이면 그 행의 gate 는 "읽지 않음 (도구)" 이고 그 행이 드는 판정은 가르지 못함이다.
  - G3, V-read, G-long (창의 합) 은 앞과 같다.
- `ma_report_v3.py` (설계 28–31절): G1 은 측정 decoder 의 확인이고 행의 학습 양에만 쓴다 (single 1.0; multi 0.75, 1.0, 1.5). 두 합에서 P_EncDec 0 step 을 뺀다. 0.90–1.10 밖이면 그 행의 gate 는 "읽지 않음 (도구)" (실패로 세지 않음), 그 행의 그 양 e 칸은 모든 창에서 "읽지 않음 (도구, G1)", 그 행이 드는 판정과 견줌은 가르지 못함이다. 그 양을 학습하지 않은 행에게는 시험 양이라 V-read 로 읽고, 양에 따로 까닭을 붙이지 않는다.
  - 0 인 step 이 없으면 `ma_report.py` 와 값이 같다 (키 셋과 표 한 절이 늘어난다).
- `ma_report_v4.py` (설계 33절): 한 행에 도구 학습 양과 G2/G3 실패가 함께 있으면 gate 가 먼저다. 도구 양을 뺀 학습 양의 G2, G3 로 checkpoint 수를 세어, 수에 닿지 않으면 "읽지 않음 (<행> 의 gate)", 닿으면 "읽지 않음 (도구)" 다.
- `run_ma_eval_v6.sh`: `report` 단계가 `ma_report_v4.py` 를 부른다. sha256 확인에 `SHA256SUMS_ma_eval_v6` 를 쓴다. 앞의 `ma_report_v2.py`, `ma_report_v3.py`, `run_ma_eval_v4.sh`, `run_ma_eval_v5.sh` 는 쓰지 않는다. 나머지는 `run_ma_eval_v3.sh` 와 같다.

## 사용

`README_run_ma_eval_v3.md` 와 같고 runner 이름만 `run_ma_eval_v6.sh` 다. v3 가 만든 `prep`, `eval` 출력은 같은 `ma_eval.py` 가 만든 것이라 그대로 쓴다.

## 시험

- `tests/test_ma_report_v4.py`: 앞 시험 전부, 0 이 없는 입력에서 `ma_report.py` 와 같은 출력, 27절의 두 경우, 28–31절의 G1, 33절의 순서.
- `tests/test_run_ma_eval_v6.py`: v3 의 시험에서 `report` 가 `ma_report_v4.py` 를 부르는지 확인한다.
