# run_ma_eval_v2.sh

`run_ma_eval.sh` (SHA256SUMS_ma_eval 11a53dd6) 의 새 판이다. python 파일은 바뀌지 않았다. 단계, 입력, 출력은 README.md 와 같다.

## 바뀐 것

- 호출을 `$MA_PY -B …py` 에서 `$MA_PY …py` 로 바꿨다. `-B` 는 `PYTHONDONTWRITEBYTECODE=1` 로 대신한다. `py_with_stubs.sh` 는 첫 인자가 `.py` 일 때만 stub 을 건다.
- 그 밖은 앞 판과 같다. sha256 확인에 `SHA256SUMS_ma_eval_v2` 를 더했다.

## marker 를 볼 때 (앞 판과 같은 동작)

- `rows`, `tokens` 안에서 실패하면 `<stage>_FAILED` 가 생기지 않고 0 이 아닌 값으로 끝난다. 끝난 코드와 로그를 함께 본다.
- 앞 실행의 `_FAILED` 는 지워지지 않는다. 다시 실행하기 전에 지운다.

## mujoco_py 가 없는 host 에서

```bash
export MA_PY=$DINO_WORK/results/ptc_other/py_with_stubs.sh PO_STUB_REAL_PY=<dino_wm env 의 python>
bash $DINO_WORK/results/multi_amount/run_ma_eval_v2.sh <stage>
```

앞 판이 만든 `prep`, `eval` 출력은 같은 python 파일이 만든 것이라 그대로 쓴다.

## 시험

`tests/test_run_ma_eval_v2.py`: 기록만 하는 가짜 python 으로 직접 호출과 wrapper 호출의 인자 순서, DONE marker, 실패할 때 끝난 코드를 확인한다.
