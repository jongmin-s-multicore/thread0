# Comparison: Designer result.md (sections 3–4, sand_sim contact) vs sealed reading_contact.md

- 적은 때: 2026-12-09T08:59:09Z (Analyst `[a1de9c]`).
- 견준 문서:
  - Designer 3절 판 (봉인 읽기를 열기 전, `lab-snap 76b36252`): `result_at_20261209T085705Z.md` (`5c833c7e2da58f3b4933d8aa0089008df1ea7d65b019efc6a6a29de67e1a034b`)
  - Designer 4절 추가 판 (봉인 읽기를 연 뒤): `result_at_20261209T085838Z.md` (`45231f4b97fddf28b37aad97102e31945dcd51aeec1654bf39ae563b887af3bd`; 3절 본문 수정 0)
  - Analyst 봉인 읽기: `ma_contact_20261209T085204Z.json` (`bf635be5`), `reading_contact.md` (`82f531cd`), 및 원본 `contact_sand_sim_test_v2.json` (`9f4daeec`)

## Checked items

- **순서 확인**: Designer 3절 (`5c833c7e`) 이 `lab-snap 76b36252` (08:57:57Z) 에 기록된 뒤 4절 (`45231f4b`) 만 추가됐다.
- **숫자 전수 대조 (소수 셋째 자리 반올림)**:
  - 3.1 표의 일곱 양 × 일곱 열 (총 49 개 숫자: W1 `E_c` 1.000, W1 `F_c` `0.967 / 0.992 / 0.996 / 0.992 / 0.999 / 1.000 / 1.000`, 전체 `E_c` 1.000, 전체 `F_c` `0.747 / 0.807 / 0.848 / 0.872 / 0.919 / 0.939 / 0.969`, 입자 규칙 W1 `E_c` 1.000, `V-push` 닿음 비 평균 `0.931 / 0.941 / 0.948 / 0.954 / 0.958 / 0.963 / 0.974`, pixel 대 입자 frame 일치 비 `0.807 / 0.860 / 0.896 / 0.915 / 0.957 / 0.973 / 0.984`) — 모두 일치.
  - 민감도 서술 (`delta_0.05_amin_0.02`: 일곱 양 전체 `E_c = 1.000`, `F_c = 0.527–0.877`) — 일치.
  - 41절 단서 미부착 (`caveat = []`), 비접촉 episode `0` 개, 1–2절의 `H-width`·`H-model` 판정 및 봉인 문장 유지 — 모두 일치.

## Differences

- 어긋나는 값, 조건, 판정이 **없다** (봉인 읽기는 W1 표준 오차와 접촉 `R̄` 표 `Real = 1` 을 더 적었고, Designer 3절은 전체 276 frame 요약과 `V-push`, `δ = 0.05` 민감도를 더 적었으며 4절이 이를 그대로 밝혔다; 참고로 136 행 Record 줄 하나에 앞 실험 기록 문구가 잘못 붙어 있으나 본문 3–4절에는 영향 없음). `sand_sim` 접촉 서술 대조는 닫는다.
