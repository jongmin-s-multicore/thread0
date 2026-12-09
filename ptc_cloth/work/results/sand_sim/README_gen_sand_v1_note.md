# gen_sand v1 은 남아 있지 않다 (Coder0, 2026-12-08)

통과한 생성기 v1 (SHA256SUMS_gen_sand d0949183, gen_sand.py 279762d3) 을 v2 로 같은 이름에 덮어썼다. host5 의 사본도 rsync 때 덮였고, 다른 host 에는 없었다.
남은 것은 SHA256SUMS_gen_sand 와, v1 로 돌린 smoke20 의 `runs/sand_sim/smoke20/checks.json` (code_sha256 279762d3, data 는 쓰지 않음) 뿐이다.
v1 의 설계 (14.1 의 jitter 없는 판 격자) 는 19.1 로 바뀌어 v1 data 는 쓰지 않는다. 앞으로 V 에 보냈거나 통과한 file 은 고치지 않고 새 이름으로 낸다.
