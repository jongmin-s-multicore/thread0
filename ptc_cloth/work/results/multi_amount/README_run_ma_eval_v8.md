# ma_eval_v3 / run_ma_eval_v8: PT-C-TF 행 (2026-12-09, Coder1)

부탁은 Lab 이 했다. 이름과 파일은 Coder0 과 맞췄다. 통과한 `ma_eval_v2.py`, `run_ma_eval_v7.sh` 는 고치지 않았다.

- 새 행: `PTCTF_single`, `PTCTF_multi`. 폴더 `train_runs/multi_amount/PTCTF_<env>_<cell>_s<seed>` (config.json 의 arm `TF`, checkpoint step 은 PT-C 와 같음).
- model 은 `results/ptc_split/rs_models.build("PT", "TF", None)` (PT-C 와 같은 network). 통계, action 정규화, rollout 은 PT-C 와 같다.
- runner v8 은 PT-C-TF 만 `ma_eval_v3.py` 로, PT-C 와 DINO-WM 은 그대로 `ma_eval_v2.py` 로 부른다. 나머지 단계와 폴더는 v7 과 같다. host 에 `results/ptc_split/rs_models.py` 가 있어야 한다.
- `ma_eval_v3.py` 의 파일에는 설계 38.3 의 움직임 key 가 더 있다: `move/pred/<a>`, `move/real/<a>` (n, 55). frame 사이 token 차의 제곱합 (표준화 전 공간) 이고 frame 0–3 은 NaN 이다. 다른 key 와 값은 `ma_eval_v2.py` 와 같다.
- 출력 이름은 `eval/PTCTF_<cell>_e<k>.npz`. report (`ma_report_v4`, `ma_report_seeds`) 는 이 파일을 읽지 않는다. PT-C-TF 의 표와 읽기 규칙은 설계가 나온 뒤에 만든다.

```
CUDA_VISIBLE_DEVICES=<g> bash $DINO_WORK/results/multi_amount/run_ma_eval_v8.sh rows [seed]
```

시험: `tests/test_ma_eval_v3.py`, `tests/test_run_ma_eval_v8.py` (실행법은 README_run_ma_eval_v7.md 와 같다).
