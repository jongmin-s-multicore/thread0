# Pour Water R-TF, seed 0 과 2: report_v2 와의 대조

시각 2026-12-10T18:26:34Z. 견준 것: 봉인 읽기 `reading_pour_rtf_seeds02.md` (363dafcb, 출력 03415217) 와 `runs/ptc_other/pour_s2/report_seeds02` 의 `values.json` (25b41926), `tables.md` (d662aabf). report 는 Engineer 의 값 V 통과 알림 (ptc_other §110) 뒤에 열었다.

## 결과: 같다

판정, 표시, gate, 꼬리가 모두 같다. 고칠 것은 report 의 "(card 차 안)" 두 칸을 읽는 법 하나다.

| 항목 | 견준 칸 | 가장 큰 차 |
|---|---|---|
| 입력 sha256 | 31 / 31 | 같다 |
| gate G1, G2, G3 (두 행, seed 0 과 2, checkpoint 5) | 60 | 6e-17 |
| 이른 채움 Δ_r 와 구간, early px | 36 | 0 |
| b_ind (seed 마다, 평균) | 18 | 7e-18 |
| m (seed 마다, 평균) | 72 | 1e-17 |
| R̄ 의 행 값 | 6 | 2.7e-6 |
| D 와 구간 (물 많음, 물 적음) | 6 | 1.3e-5 |
| H-tf-pour-R, hold, early-hold | | 거짓, 못 미침 / 가르지 못함, 참. 같다 |

## R̄ 의 작은 차

seed 2 의 PT-C 값만 다르다 (seed 0 의 R-TF 는 차 0). report 는 R̄ 의 분모를 행의 평가 file 에 있는 Enc-Dec 로 내고, 내 script 는 DINOWM_pour.npz 의 Enc-Dec 로 낸다. seed 2 는 RTX 3090 에서 평가해 Enc-Dec 가 최대 3 px 다르다. 행의 Enc-Dec 로 다시 내면 PT-C s2 의 점 값이 report 와 12 자리까지 같다. 어느 표시도 문턱에서 이 차만큼 가깝지 않다.

## report 의 "(card 차 안)" 2 개

| 칸 | 조건 | 값 | 표시 |
|---|---|---|---|
| 이른 채움 ind, R-TF − PT-C | 구간 위 끝과 0 | −0.00080 | 다르지 않다 |
| 이른 채움 ind, PT-C − DINO-WM | 구간 위 끝과 0 | −0.00046 | 다르지 않다 |

둘 다 "다르지 않다" 표시에서 구간 끝과 0 을 견준 것이다. 32.2 와 34 절 1 대로 버린다. 둘 다 범위 안 group 의 서술 칸이고 판정 표시가 아니다. 남는 "(card 차 안)" 은 없다. `tables.md` 3 절 ind 줄의 "(card 차 안)" 은 문장에 옮기지 않는다.

## 문장에 옮길 때

- R-TF 의 값은 seed 0 하나다. "두 seed 확인" 이라고 쓰지 않는다.
- report 2 절의 서술 견줌 (PT-C (s0, s2) 대 DINO-WM, 예: 물 적음 "PT-C 가 더 지킨다") 은 판정이 아니다. PT-C 대 DINO-WM 의 판정은 29.3 대로 seed 0 이다.
