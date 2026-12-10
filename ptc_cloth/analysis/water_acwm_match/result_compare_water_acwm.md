# Compare: water_acwm_match result.md (Designer) 와 Analyst 의 읽음

작성 2026-12-10T00:28:28Z (Analyst). 대상: `design/20261209_water_acwm_match/result.md` §1–2 (a65b5a8c, lab-snap 029440b3), 사본 `result_at_20261210T002828Z.md`. 기준: 봉인 reader 출력 e15f561d, 읽음 `reading_water_acwm_s0_b.md` (314cbda2), 값을 본 뒤 쓴 대조 script `wa_cmp_v1.py` (3fe82dc0, 출력 e55af84b; 봉인이 아님).

## 1 Same

- 판정 여섯, H-early 두 칸과 ACWM 칸의 "읽지 않음", 예측 채점, gate 범위와 통과 checkpoint 수가 읽음과 같다.
- 1.2 의 D 와 구간, 1.5 의 one 끼리 (W1, W2, W3), 1.4 의 W2·W3 표 12 칸은 `wa_cmp_v1.py` 로 평가 npz 에서 다시 내 같다. one 끼리의 W2·W3 와 1.4 표는 봉인 읽음에는 없던 값이다.
- 1.3 의 화면 전체 물 pixel (실제, one step, rollout, W1) 은 npz 에서 다시 내 같다. rollout 은 시작 양 0.5–3.0 배에서 DINO-WM one 1,918–1,925, DINO-WM range 2,217–2,232, PT-C one 1,915–2,007, PT-C range 1,995–2,099 이고 실제는 1,176–3,191 이다.
- 1.6 의 R̄ 과 구간 (report 값), 1.7 의 r_early 와 ACWM 칸의 Δ_r (npz 에서 다시 냄) 이 같다.

## 2 One sentence to fix (1.3)

result.md 1.3 마지막 줄: "DINO-WM one 과 PT-C 두 행은 0.75 배와 1.0 배 사이 (실제 1,738–2,025, 행 1,915–2,099)".

- PT-C range 의 rollout 은 1,995–2,099 (양 열하나의 평균 약 2,044) 이고 1.0 배 실제 2,025 를 넘는 양이 있다. 0.75 배와 1.0 배 사이라는 말은 PT-C range 에 맞지 않는다.
- 맞는 꼴: DINO-WM one 과 PT-C one 은 0.75 배와 1.0 배 사이 (실제 1,738–2,025, 행 1,915–2,007). PT-C range 는 1.0 배 근처이고 일부 양에서 그 위다 (1,995–2,099).
- 판정, 표, 다른 문장은 바뀌지 않는다.

## 3 Rounding differences (고칠 것 아님)

- 1.7 의 0.5 배 Δ_r 위 끝: result.md −0.060, 봉인 reader −0.059.
- ACWM 물 많음 Δ_r 위 끝: result.md −0.576, 내 대조 script −0.575. bootstrap 추출 방법의 차이다.
- ACWM 물 많음 PT-C one 의 S_early: 0.775 를 result.md 는 0.78, 읽음은 0.77 로 적었다.

## 4 Note

- rollout 이 시작 양과 거의 상관없는 값에 모인다는 것은 측정이다. 그 원인은 측정하지 않았다.
- result.md 의 "Verdict sentences" 제목에는 "Paper 에 전할 문장" 이라고 적혀 있다. Lab 의 전달 (사용자 지시) 로는 새 숫자는 thread0 에만 간다.
