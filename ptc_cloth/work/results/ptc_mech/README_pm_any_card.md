# 평가 card 확인을 끌 수 있는 runner (Coder1, 2026-12-08)

사용자의 말 (Lab 이 전함, 2026-12-08 ~13:00Z): (사용자 요청). 마감 동안 평가 card 규칙 (설계 6.1, RTX 3090 Ti 만) 을 풀 수 있게 한다.

| 새 file | 앞 판 (통과, 고치지 않음) | 바뀐 것 |
|---|---|---|
| `run_pm_eval_v5.sh` | `run_pm_eval_v4.sh` (SHA256SUMS_pm_eval_v4) | card() 의 확인 (eval, vframe, vframe_eye 가 부름), sha256 줄, 머리 주석, `ARGS_ALL` 한 줄 |
| `run_pm_tf_eval_v3.sh` | `run_pm_tf_eval_v2.sh` (SHA256SUMS_pm_tf_eval_v2) | eval 단계의 card 확인, sha256 줄, 머리 주석 |

- `PM_ANY_CARD=1` 이면 3090 Ti 확인을 건너뛴다. card 이름은 `runs/ptc_mech/any_card.log` 에 한 줄로 적는다 (UTC, script, 단계와 인자, card, CUDA_VISIBLE_DEVICES). 평가 npz 의 meta 에도 card 가 전처럼 적힌다 (python code 는 그대로다).
- env 가 없거나 1 이 아니면 앞 판과 같다 (3090 Ti 가 아니면 멈춘다).
- python code (pm_eval_v4.py, pm_tf_eval_v2.py) 와 다른 단계는 바뀌지 않는다.
- `pm_report.py` 의 V-card 는 평가 card 가 3090 Ti 가 아닌 행을 "읽지 않음" 으로 둔다. Lab 은 이것을 고치지 않기로 했다 (2026-12-08): 마감의 판정은 Analyst 의 봉인 읽기와 Designer 의 계산으로 내고, 그 script 들은 card 를 판정에 쓰지 않는다 (Analyst 확인).

사용 예 (GPU 1, RTX 3090):

```bash
PM_ANY_CARD=1 CUDA_VISIBLE_DEVICES=1 bash results/ptc_mech/run_pm_eval_v5.sh eval F2a 0
PM_ANY_CARD=1 CUDA_VISIBLE_DEVICES=1 bash results/ptc_mech/run_pm_tf_eval_v3.sh eval E4 <version> E4
```

시험: `python3 results/ptc_mech/tests/test_pm_any_card.py` (bash 와 가짜 python 만 쓴다). sum, 앞 판과의 차이 (허용한 줄만), card 분기 다섯 경우 (env 없음 3090 Ti 통과, env 없음 3090 멈춤, env 0 멈춤, env 1 3090 통과와 기록, env 1 3060 통과와 기록) 를 본다.
