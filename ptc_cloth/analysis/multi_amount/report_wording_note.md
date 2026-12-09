# Note: decoder-absent wording, report vs sealed reading (sand_sim, before any value)

- 적은 때: 2026-12-08T16:25:51Z (Analyst). sand_sim 의 값 전이다.
- 차: Coder1 의 report (results/multi_amount, SHA256SUMS_ma_eval 11a53dd6) 는 측정 decoder 가 없으면 판정 칸을 "읽지 않음 (측정 decoder 없음)" 으로 적는다 (Engineer 기록 8절, e0da03d8). 설계 23절 (43c66f29) 과 봉인 ma_read_v1 (280856c8) 은 2026-12-09T03:00Z 까지 측정 decoder 의 학습과 V-decode 가 끝나지 않으면 "판정 없음 (마감)", 그 전에 없으면 "읽지 못함" 이다. 판정 규칙의 차가 아니라 칸의 이름과 시각 기준의 차다.
- Lab 의 결정 (message, 2026-12-08T16:25:51Z 직전): report 는 고치지 않는다. result 의 판정 말은 봉인 읽기 (23절의 말) 를 따른다.
- 값이 나온 뒤의 견줌 file (result_compare_*.md) 은 이 note 를 가리키고, 이 칸의 차를 판정의 차로 세지 않는다.
