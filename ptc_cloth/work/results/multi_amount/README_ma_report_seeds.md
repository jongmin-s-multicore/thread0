# 두 seed 를 함께 읽는 표와 water report (2026-12-09, Coder1)

설계 `results/lab/design/20261209_multi_amount` 36.2, 36.3. 판정과 표시는 Analyst 의 봉인 reader 가 낸다. 이 report 는 서술 표만 쓴다.

```
python ma_report_seeds.py --env sand  --seed0 runs/multi_amount/sand  --seed1 runs/multi_amount/sand/seed1  --out runs/multi_amount/sand/report_seeds
python ma_water_spill.py <water data> runs/multi_amount/water/spill.json
python ma_report_seeds.py --env water --seed0 runs/multi_amount/water [--seed1 runs/multi_amount/water/seed1] --spill runs/multi_amount/water/spill.json --out runs/multi_amount/water/report
```

- seed 마다의 값은 통과한 `ma_report_v4.py` 를 그대로 불러 낸다. 이 파일은 고치지 않았다.
- 행의 값은 gate 를 넘은 seed 의 평균이다 (W2, W3 는 G-long 도 넘은 seed). bootstrap 의 뽑기는 모든 행, seed, checkpoint 에 같고, seed 평균을 뽑기마다 낸다.
- gate 를 도구 때문에 읽을 수 없는 seed 는 평균에서 빼고 이름을 적는다. 설계 36.2 에 없는 경우라 이렇게 정했다.
- D = X 의 행 값 − Y 의 행 값. 옆에 seed 마다의 X, Y, 같은 seed 번호의 차를 적는다. 36.2 의 seed 조건은 이 칸으로 확인할 수 있다.
- 한 seed 만 주면 그 seed 의 표다 (water 의 seed 1 이 아직 없을 때).
- water 는 v4 글의 "모래" 를 "물" 로 바꿔 쓴다.
- `ma_water_spill.py` 는 입자 위치가 있는 앞 20 episode 로 계산한다 (36.3, Designer 확인). 떨어진 입자의 화면 자리에서 6 pixel 안의 물색 pixel 을 센다. 입자 하나의 그림 크기를 어림한 값이라 비는 어림이다. 512 영상의 model frame 55 개를 쓴다.
- meta 의 seed 와 env 가 부른 것과 다르면 멈춘다. 출력은 덮어쓰지 않는다.

## 시험

```
CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- envs/dino_wm/bin/python -B results/multi_amount/tests/test_ma_report_seeds.py
```

`tests/test_ma_water_spill.py` 도 같은 방법이다.
