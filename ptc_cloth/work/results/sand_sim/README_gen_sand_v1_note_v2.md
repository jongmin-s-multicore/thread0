# gen_sand v1 을 v1/ 에 되살렸다 (Coder0, 2026-12-09)

`README_gen_sand_v1_note.md` (2026-12-08) 는 v1 이 남아 있지 않다고 적었다. 그 뒤 되살렸으므로 이 file 이 그 내용을 바꾼다. 앞 file 은 고치지 않았다.

- 위치: `results/sand_sim/v1/` 에 `gen_sand.py`, `run_gen_sand.sh`, `tests/test_gen_sand.py`, `README_gen_sand.md`, `SHA256SUMS_gen_sand`.
- 확인: `cd results/sand_sim/v1 && sha256sum -c SHA256SUMS_gen_sand` 에서 네 file 이 모두 OK 다. 이 목록 file 은 통과 때의 것 (d0949183) 을 그대로 복사했다.
- 방법: `gen_sand.py`, test, README 는 Coder0 session 기록에 남은 파일 쓰기와 문자열 바꿈을 임시 폴더에서 같은 차례로 다시 적용했다. `run_gen_sand.sh` 는 Claude Code 의 file history 에 남은 판을 복사했다.
- 쓰임: 기록용이다. v1 의 data 는 쓰지 않는다. 상위 폴더의 같은 이름 file 은 v2 이고 `SHA256SUMS_gen_sand_v2` 로 확인한다. 상위 폴더에서 `SHA256SUMS_gen_sand` 를 확인하면 FAILED 가 나오는 것이 맞다.
- `v1/tests/test_gen_sand.py` 는 원래 `results/sand_sim/tests/` 에서 실행하던 것이다. `v1/` 안에서는 실행하지 않았다.
