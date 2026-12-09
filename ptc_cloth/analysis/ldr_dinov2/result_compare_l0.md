# Compare: Designer result.md 1절 (L0) and the sealed reading

- 견준 때: 2026-12-08T16:2xZ (Analyst). 기록에 적은 시각은 아래 STATUS 줄의 `date -u` 값이다.
- Designer: `design/20261208_ldr_dinov2/result.md` 의 사본 `result_at_20261208T161916Z.md` (sha256 `c895b336`), 1절 (2026-12-08T16:19:10 UTC). Designer 는 1절을 쓰기 전에 Engineer 기록의 L0 값과 class 를 보았다고 적었다 (그 file 의 Note).
- 봉인 읽기: `ldr_read_v5.py` (`7ea22d47`) 의 출력 `ldr_read_20261208T161605Z.json` (`4f47b18f`), record `reading_l0.md` (`abfe921e`).

## Same

| 칸 | Designer | 봉인 | 같은가 |
|---|---|---|---|
| 빠른 쪽 clip (씀) | 88 (88) | 88 (88) | 같음 |
| 빠른 쪽 평균, Real, slope | 5.287, 5.291, 1.002 | 5.287, 5.291, 1.002 | 같음 |
| 빠른 쪽 k = 10 (clip) | 5.207 (51) | 5.207 (51) | 같음 |
| 범위 안 평균, Real, slope | 2.502, 2.506, 0.996 | 2.502, 2.506, 0.996 | 같음 |
| 느린 쪽 평균, Real, slope, k = 10 | 0.474, 0.473, 1.016, 0.478 | 0.474, 0.473, 1.016, 0.478 | 같음 |
| follows 문턱 | 평균 ≥ 4.741, slope ≥ 0.5 | 4.741, 0.5 | 같음 |
| class (빠른 쪽) | follows | follows | 같음 |
| V-read-L0 slope (빠름, 느림, 안) | 0.997, 0.995, 0.996 | 0.997, 0.995, 0.996 | 같음 |
| 빈 예측 frame | 0 | 0 | 같음 |
| 예측 9, 10 | 맞음, 맞음 (5.21) | 맞음, 맞음 (5.207) | 같음 |

## Differences (판정에 닿지 않음)

1. 범위 안의 k = 10 평균: Designer 2.502, 봉인 출력 2.5014995 (내 record 의 표는 2.501). 셋째 자리의 반올림 차다. 봉인 값을 셋째 자리로 반올림하면 2.501 이다. Designer 의 계산 (`l0_calc.json`) 이 다른 값 (2.5015 이상) 을 냈는지, 적을 때 반올림이 달랐는지는 보지 않았다. 서술 칸이라 class 와 예측에 닿지 않는다.
2. V-read-L0 의 평균 차: Designer 는 부호 있는 값 (−0.021, −0.002, −0.010) 을 적고, 봉인 script 는 설계 13.3 의 |차| 를 적는다 (0.021, 0.002, 0.010). 크기는 같다. Engineer 도 l0_report 가 abs_diff 꼴이라고 적었다.

## Designer's sentence and reading

- Designer 의 문장 ("원래의 LDR 은 학습 범위 [1, 4] 보다 빠른 공 (88 clip, 참 속도 평균 5.29) 을 follows 로 낸다 …") 의 값은 봉인 출력과 같다. 봉인 출력의 문장은 설계 5절의 꼴 그대로 "원래의 LDR 은 그들의 빠른 공을 follows 로 낸다 (공개 checkpoint, 부호 있는 속도)" 다.
- Designer 의 "범위 쪽 옮김을 숨기지 않았다" 와 6절의 "문헌 쪽의 근거" 는 설계 5절의 L0 줄 ("follows 면 … 문헌 쪽의 근거, pulled 면 … 숨겼다는 뜻") 을 따른 서술이다. 봉인 script 는 이 서술을 내지 않는다.
- 빠른 쪽 37 clip 이 k = 10 에서 빠진 까닭을 Designer 와 Engineer 는 "frame 13 에서 공이 화면 밖" 이라고 적었다. 내 record 는 참값 자리 (x_gt_sim) 가 NaN 이라는 것까지만 셌다.
- Designer 의 1.3 (D2 를 L0 와 견주는 틀) 은 D2 의 값 전에 쓴 서술의 틀이다. 봉인 v5 의 판정 규칙 (H-D2, H-D1, H-TF) 과 겹치지 않는다. D2 의 값이 나온 뒤 이 틀대로 쓰였는지 견준다.

## Designer's section 2 (사본 result_at_20261208T162000Z.md, sha256 755f32d7)

- Designer 는 1절이 lab-snap 에 들어간 뒤 봉인 읽기를 열고 2절에 "다른 것: 없다" 라고 적었다. 위 두 차 (k = 10 반올림, V-read 의 부호 꼴) 를 Designer 도 같게 적었다. Designer 는 반올림 차를 "넷째 자리" 라고 적었으나, 2.5014995 를 셋째 자리에서 반올림할 때의 차다. 값 자체는 같다.
- Designer 는 1.1 의 "화면 밖" 을 내 record 의 읽기 (참값 자리가 NaN, 까닭은 확인하지 않음) 로 고쳐 읽는다고 적었다. Engineer 기록은 "공이 화면 밖" 이라고 적었다. 셋 가운데 까닭을 따로 확인한 쪽은 없다.
- 이 견줌을 닫은 때: 2026-12-08T16:20:44Z.
