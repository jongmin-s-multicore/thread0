# Addendum to reading_cpu.md (1fe32d20)

- 쓴 때: 2026-12-08T10:40:06Z. reading_cpu.md 는 고치지 않고 이 file 로 덧붙인다 (Designer 의 result.md 2절 a0cb7ab7 의 부탁).
- E1 의 문장 "세 행 모두 LS 가 0.96–0.99 이다. 출력 token 의 변화는 거의 모두 자기 자리의 3×3 이웃에서 온다" 옆에 이 문장을 붙여 읽는다: 자기 token 항에는 −I 가 들어 있어 9/196 은 기준선으로 읽지 않는다. 판정은 행 사이의 차로 낸다. 그래서 LS 의 크기는 network 의 국소성과 −I 가 섞인 값이다.
- 판정 문장의 범위: L 과 V 의 거짓은 CPU 행 (저장 checkpoint 세 seed 씩) 만으로 났다. 문장의 "(seed 하나)" 는 "(cloth mid4, 4.2 배, 저장 checkpoint 세 seed 씩)" 으로 읽는다. 봉인 script v20 이 이 말을 낸다.
