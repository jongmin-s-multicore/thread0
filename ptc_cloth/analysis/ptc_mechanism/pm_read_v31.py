"""Analyst (2026-12-08), VERSION 31 (= version 30 39540da2 plus design 58, 7b60d90f; replaces version 30; before any F2c value): F2c arrives
before the deadline. F (F2c 의 읽기) is read by 37.4 (the version-11 block, kept unchanged) when the F2c evaluation and V-frame ended by
2026-12-09T00:00:00Z: the five evaluation files RUNS/eval/F2c_s0_e26..30.npz exist with mtimes <= the deadline, the Engineer's locked eye count
(vframe_eye2_F2c_s0.json "locked_utc") and the Analyst's eye count (--eye JSON, "F2c" -> "utc") both exist with times <= the deadline. A F2c that
diverged or was skipped (bench) is also read (37.4 has its lines). Otherwise "판정 없음 (마감, 58: <what is missing>)". Design 58 says the only possible
reading is "거짓 (E2 반대)" (E2 반대 is already one of fopp); the version-11 block gives it. Beside it, as narrative (58): the F2c gate count (of 5),
the two eye counts, s_in, s_out, the Γ share of the force (in range, 4.2) (37.3 notes: s_in > 0.01 -> "엄격한 꼴의 시험으로 읽지 않음", s_out > 0.05 -> "4.2 배의 덧붙임을 내지 않음"), the 4.2 u and
the 4.2 mark vs C. Predictions 37-40 are computed (version 11) when read in time, else "읽지 못함 (마감)". F (the F2b reading), H-LG and the rest are
version 30.
VERSION 30 text follows.
Analyst (2026-12-08), VERSION 30 (= version 29 0a1dc5c6 plus design 56, 2a5527ac; replaces version 29; before the values): T1-q1 is not done
either; T is read from T2 alone (16.5): T2 C vs M "다르지 않다" or "M 이 더 맞다" -> 거짓, else "가르지 못함 (T1 을 마감으로 하지 않음)"; prediction 18 is
"읽지 못함 (마감)". E3 s1 and E6 s1 are not done (no seed-1 text). F (F2c 의 읽기) and H-LG are "판정 없음 (마감)" (their values, when present,
stay in the output as narrative) -- corrected by design 57 (f0e873d3) for H-LG: LG s0 diverged (gate fail), so H-LG is read by the 34-35 rules
from F2a (F2b diverged): F2a passes -> the 34.3 fourth line; F2a fails -> "H-LG 거짓 (1 step 의 KDK 안에서)" with the 16.2b caveat and "(T1 은 마감으로
하지 않음)"; F2a unread -> "가르지 못함 (F2 를 아직 읽지 못함)"; the sentence gets "LG 는 학습 발산 (seed 0)" when LG diverged. Only F (F2c 의 읽기) is
"판정 없음 (마감)". Predictions 34-36 as computed (34 from the bench record r.json; 35, 36 false when LG diverged), 37-40 "읽지 못함 (마감)". No card in
sentences (56, 44.1).
VERSION 29 (= version 28 0bfa2662 plus design 55, 260c36d4 (deadline 2026-12-09, the user's words through Lab), and the
Engineer's record-89 note; replaces version 28; before any T1 / E2 value): T1-q8 and T1-p8 are not done: the T1 table is always the "하지 않음" line
("T1-q8, T1-p8 을 마감으로 하지 않음 (55)") whether or not RUNS/t1q8_s0/m.json exists; T is "가르지 못함 (T1 의 m = 8 칸을 마감으로 하지 않음)" unless T2
gives the false side (16.5); the 16.2b KDK line (F2a and F2b both fail) is "거짓 (1 step 의 KDK 안에서)" with its caveat and "(T1-p8 은 마감으로 하지
않음)"; the H-LG T1 line (35) gets "(마감)"; predictions 19, 20, 21, 23 are "읽지 못함 (마감)"; 18 (T1-q1 gate) is read when T1-q1 is done. E2: an E2
file whose px/roll/<set> has a number of episodes different from the paired C file is a record problem (record 89, note 1).
VERSION 28 (= version 27 62ac8d00 with the E2 input per checkpoint and design 54; replaces version 27; before any E2 value):
E2 files are RUNS/e2/C_s<k>_<swap|shuffle>_e<K>.npz, K = 26-30 (Coder layout; the pair is the stored runs/cloth_mid4/eval/PTC_s<k>_e<K>.npz, whose sha
must equal the E2 file's meta "pair_sha256"). u_swapped of a seed = mean over the five checkpoints (the seed-value rule), D_p2 and its mark as before.
Design 54 (swap only, Designer's reading): Delta_s = mean over checkpoints of [ln sum px(가, ck) - ln sum px(C, ck)] (step 4-12, episodes), interval with the
same episode draws for all checkpoints; theta_s = Delta_s / mean over checkpoints of [ln sum px_C(1.00x, rows 0..n-1, ck) - ln sum px_C(set, ck)]
(narrative); Q5 at 4.2x: "1.00 배 쪽" = >= 2 seeds Delta < 0 with hi < 0 and no seed lo > 0; "반대 쪽" = the mirror; else 가르지 못함 (output
E2["Q5 (54)"]). Record problems: some but not all of the 30 files, a single-file layout without per-checkpoint files, a missing meta, pair_sha256 or set.
VERSION 27 (= version 26 8825584b with one fix, Engineer record 83; replaces version 26): m3.json carries the B, M, C
families only (pm_p_v2), so its "seeds" must have exactly the keys B, M, C and equal m1.json "seeds" on them; m2.json "seeds" still equals m1.json.
VERSION 26 (= version 25 a52c67fe with design 52-53 and two record checks; replaces version 25; before any P value):
(1) V-rerun is read from RUNS/p/v_rerun_v2.json (Coder's P v2; v_rerun.json is not used) per seed (53): m1.json must carry "seeds" (read seeds),
"seeds_design" (= 29.1) and "unreadable"; every design seed missing from "seeds" must be in "unreadable" and have row_summary[<row>_s<k>].readable
false in v_rerun_v2.json, every read seed readable true; else record problem. A row is read from its remaining seeds; B and C need >= 2 of 3, M
and nine-size rows >= 1, else the row is "읽지 못함 (check: V-rerun)". P: B unreadable -> "읽지 못함 (check: V-rerun, B 의 seed 가 하나 이하로
남음)"; C unreadable -> P3 not read, 거짓 by P1 or P5 as before (V-probe passed), else "가르지 못함 (check: V-rerun, C 로 P3 를 읽지 못함)" (Designer);
dropped seeds add "<row> 는 seed a, b (seed c 는 V-rerun 에서 빠짐)" to the P sentence. The overall "passed" of v_rerun_v2 is narrative.
(2) RUNS/eval/tf/*.npz present without the collected RUNS/eval/dino_pm.npz is a record problem (exit 3).
VERSION 25 (= version 24 9b2c3f30 with the P layout of Coder 2026-12-08T10:5xZ, before any P value; replaces version 24):
M2 row values are the mean over seeds of the per-seed medians (nan-aware) of rho and beta from m2.json per_seed[<row>_s<k>]["a420"] (the 29.3 row
rule; version 24 took the median of the pooled list); the beta interval resamples episode indices once per draw for all seeds of the row; a missing
per_seed entry or unequal episode counts is a record problem. k_spring (narrative) uses m1.json "d" (51.9) when it has a200, a248, a420.
VERSION 24 (= version 23 11ab23ac with design 50-51 and Coder's layout answers; replaces version 23):
(1) F1 is read from RUNS/f1_v2/ (pm_f1_v2, design 50); each <cond>.json must have "version" starting "pm_f1_v2" (else record problem); RUNS/f1/
(version 1, never run) is not read. F1_DONE is RUNS/f1_v2/F1_DONE. When F1 is read, the F sentences (F2b and F2c readings) get "F1 의 u 는 frame 으로
들어오는 step 과 떠나는 step 의 action 둘 (각 PCA 8 성분)" (50). (2) P seeds (51.10, Coder): m1.json "seeds" {row: [seed, ...]} sets the seed list of
each row; the mid4 rows must equal 29.1 (B 1-3, M 0-2, C 0-2); nine-size rows use the listed seeds (files required for listed seeds only); a missing
nine-size row in "seeds", an unknown row, or m2.json / m3.json "seeds" different from m1.json is a record problem. Without "seeds" the version-23
lists hold. Nothing else changes.
VERSION 23 (= version 22 c282de84 plus Engineer record 73: RUNS/f1/F1_DONE present with no F1 value set read is a record
problem, exit 3; replaces version 22). Nothing else changes.
VERSION 22 (= version 21 8f3a4727 with the F1 input layer rewritten before any F1 value; replaces version 21): F1 is read
from RUNS/f1/<cond>.npz + .json, cond = mid4, nine, parabola (Coder layout, pm_f1 6af3f7dc). Value sets: mid4 "in_range" (the version-18 mid4/test),
mid4 "x4.2" (mid4/a420), nine "nine" (nine/test), nine "x4.2" (nine/a420), parabola "ID" (parabola/test). Per value set: <v>/n (E,), <v>/sy, <v>/yy,
<v>/sse_a, <v>/sse_a1, <v>/sse_b (E, 16). SST_d = sum_e yy - (sum_e sy)^2 / sum_e n (around the value set's mean); R2 = 1 - sum_d SSE_d / sum_d SST_d;
the bootstrap re-weights episodes and recomputes SST and SSE per draw (default_rng(0) per value set, 10,000 draws), the rest of the version-18 rule
unchanged (R2(b) >= 0.10, q̈ share >= 0.50 from <cond>.json pca.qdd_share, marks). Coder's json values and boot are copied as narrative only. A
cond with only one of npz/json, or a value set with some but not all keys, is a record problem (exit 3).
VERSION 21 (= version 20 d94859c5 with Designer's refinement; replaces version 20): when the opposite cells of a false
candidate mix CPU rows (E1, E7 cos, E7 cont) and other rows, the sentence says "(새 행은 seed 하나, CPU 행은 저장 checkpoint 세 seed 씩)";
all CPU -> "(cloth mid4, 4.2 배, 저장 checkpoint 세 seed 씩)"; no CPU row -> "(seed 하나)". Nothing else changes.
VERSION 20 (= version 19 fda41a88 with two changes; replaces version 19; written after the CPU-row reading):
(1) Designer's result.md section 2 (a0cb7ab7): when every opposite cell of a false candidate (L, V, R) comes from the stored-checkpoint CPU rows
(E1, E7 cos, E7 cont), its sentence says "(cloth mid4, 4.2 배, 저장 checkpoint 세 seed 씩)" instead of "(seed 하나)"; when any opposite cell
comes from another row, "(seed 하나)" stays. Verdicts are unchanged. (2) Engineer record 69: a CPU_<kind>_DONE marker (kind e1, e7, t2) with none
of that kind's files read is a record problem (exit 3). (3) E1 output carries the −I note (Designer): "자기 token 항에는 −I 가 들어 있어 9/196 은
기준선으로 읽지 않는다. 판정은 행 사이의 차로 낸다".
VERSION 19 (= version 18 78c1c651 with the CPU-row input layer rewritten; replaces version 18). Written after the
Engineer's value V of the CPU rows (record 67) and after the Analyst saw C seed 0 values of E1, E7, T2 in the json "sets" fields while reading the
output layout (exposure_cpu_layout.md 7cf15f80, design 48 a1184ec1). Rules, thresholds and predictions are those of version 18; only the input
reading changes:
- Inputs are RUNS/cpu/<e1|e7|t2>/<row>_s<k>.npz + .json (and e7/R.npz + R.json), sets x1.00 / x2.48 / x4.2 for ind / a248 / a420 (Coder layout
  of 2026-12-08, pm_cpu f2a9f407). A partial set of files, a missing json, a missing key or a missing "<qty>_seed" is a record problem (exit 3).
- E1: per (episode, output i) ls_i = sum over the 3 x 3 neighbourhood of outputs[i] (clipped) of T_ij / sum_j T_ij with T = J2q + J2p (C) or J2q
  (B, M); P_i = sum_j J2p_ij / sum_j T_ij; P_own_i = J2p[i, outputs[i]] / sum_j T_ij; Q_own_i = J2q[i, outputs[i]] / sum_j T_ij (4.2, 12.3). These
  (8, 49) arrays feed the version-18 E1 code unchanged. The stored LS (8,) means are written beside (narrative check). E4 from e1/E4_s0 when present.
- E7: seed values are the json "<qty>_seed" (episode x step x token medians, 13.2; cos_dq_p = cos_qp); the R reference likewise (R.json). The
  version-18 intervals (narrative only) are drawn over the per-episode medians (20,), an approximation of the whole-array draw (written).
  G is read from RUNS/cpu/e7/g.json or RUNS/e7/g.json (narrative).
- T2: e1/e2 (20, 8) per row feed the version-18 T2 code unchanged.
- Design 48.1 sentences: L gets the E1 text (replacing 42-43), V the E7 text, T the T2 text, always.
VERSION 18 (= version 17 e805cf2e plus the 47 record file named by Coder, 2026-12-08: replaces
version 17): RUNS/f2c_s0/f2c_vbench.json {rule_line_37_2, diagnosis_devices, diagnosis_bench {file, devices, finite, ...}, added_device (3 or null),
added_bench, devices, skipped, utc}. When the run and diagnostic devices differ it is required (missing -> "기록: 장치") and must say
diagnosis_devices = the diagnostic devices, diagnosis_bench.devices = the same and finite false, added_device = 3, devices = the run devices; this
is in addition to the version 17 checks (bench_d<..>.json, attempts). When they do not differ and the file exists, added_device must be null and
devices equal the run devices. The file is copied to the output.
VERSION 17 (= version 16 57e6b2bd plus design 47, 6e8968a9; replaces version 16): F2c devices.
The run's devices are devices.json "devices". A difference from the diagnostic devices (f2b_diag_rule.json "devices") is allowed only when (1) the run
devices are the diagnostic devices plus device 3 alone and (2) the V-bench record shows the diagnostic devices' bench as not finite: RUNS/f2c_s0/
bench_d<digits>.json (e.g. bench_d12.json) with "devices" equal to the sorted diagnostic devices and "finite" false; when devices.json has "attempts"
(outside runner v2, Coder 2026-12-08) it must hold that attempt with finite false and name the same bench file. Any other difference (a device missing,
another device added, the bench record missing or finite) is the record problem "기록: 장치 ..." -> F (F2c 의 읽기) "읽지 못함 (기록: 장치 ...)".
The sentence gets "진단은 장치 <diag>, V-bench 로 장치 3 을 더함" or "장치 <devices> (진단)".
VERSION 16 (= version 15 dc85e5ac with design 46, 1923b15b; replaces version 15): the
seed-1 rows enter the sentences row by row, never as "(seed 둘, 같은 표시)" (no candidate has all its predicted rows with two seeds). For each known
seed-1 row (E3, E6) the sentences of L, V, R, F and F (F2c 의 읽기) (every candidate whose predictions use that row) get "(E3 seed 1 도 같은 표시)",
"(E3 seed 1 은 <mark>)" or, when the seed-1 mark is a "읽지 않음 (...)" text, "(E3 seed 1 은 <that text>)". The verdicts stay with seed 0.
VERSION 15 (= version 14 cfaf1ea3 plus design 44.3, 9848362b; replaces version 14): rows E3s1
and E6s1 (E3 seed 1, E6 seed 1; RUNS/eval/E3_s1_e26..30.npz, E6_s1_e26..30.npz, status and host record in RUNS/e3_s1, RUNS/e6_s1, labels
E3_s1_eNN) are self-fed rows with the same gate (>= 4 of 5, no V-frame, like seed 0) and the same 4.1 mark and draws (E3s1 vs C, E6s1 vs M, the
same three ref seeds). The verdicts stay with seed 0. Sentences of L, V, R and F (the F2b reading): when both seed-1 rows are known and both marks at
4.2 equal the seed-0 marks, "(seed 하나)" becomes "(seed 둘, 같은 표시)"; otherwise for each known seed-1 row "(<row> seed 1 도 같은 표시)" when
equal, or ". <row> seed 1 은 <mark>" when different (a gate failure gives its "읽지 않음" mark). Unknown seed-1 rows add nothing. The F2c reading
sentence gets only the different-mark text. Host notes of the seed-1 rows are added like seed 0. A diverged row's 4.1 mark is written
"읽지 않음 (<row> 의 학습 발산)" (was "읽지 못함"; text only, it counts the same).
VERSION 14 (= version 13 755dcb7a plus design 44, b913a6bf, and Engineer's note of
2026-12-08T09:1xZ; replaces version 13): the user's decision (사용자 요청) (44.2): the E5 card sentence is no longer added to the L and
R sentences; it is kept in the output as a run record ("E5 run record (20.4, 44)"); e5_choice.json "chosen" is "out" (outside) or "mm" (this
machine) as written by the pm_tf_eval choice tool ("outside" also read); any other value, or E5alt present without e5_choice.json, is a record
problem (exit 3). When the E5 and E5alt 4.2 marks differ, the added text is "(같은 recipe 의 다른 run 은 <mark>)" (no card word), in the L and
R sentences and the 5.3 narrative. The output carries "card sentence (44.2)" saying that no card or torch words enter the verdict sentences.
"chosen" out/outside without chosen_card is also a record problem. Nothing else changes.
VERSION 13 (= version 12 9d0214aa with Designer's answer of 2026-12-08T09:1xZ; replaces
version 12): the P verdict uses only the three names of 29.6 when a check fails in part. Order: m1 record problem -> 읽지 못함 (기록); a check file
missing -> 읽지 못함 (not yet); V-rerun failed -> 읽지 못함 (check: V-rerun, nothing is readable); V-probe failed -> 가르지 못함 (V-probe);
then with M1 readable unless V-accel failed and M3 readable unless V-oracle failed: P1 opposite (M1 readable) or P5 opposite (M3 readable) -> 거짓;
V-accel or V-oracle failed otherwise -> "가르지 못함 (check: V-accel 로 P1–P4 를 읽지 못함)" / "(check: V-oracle 로 P5 를 읽지 못함)"; else as version 12.
Design 42 (020724dd): verdicts["E1 sentence (42)"] = "E1 (4.2): <mark>. Coder 와 Lab 이 판정 run 전에 C seed 0, B seed 1 의 episode 하나 값을 보았다
(규칙은 그 전에 고정됨)"; the E1 rules are those of version 10 unchanged.
VERSION 12 (= version 11 f5585aab with Designer's answer of 2026-12-08T09:0xZ on design 29,
dc23ffa9; replaces version 11): checks per kind (29.7): V-rerun failed or missing -> M1, M2, M3 not read; V-accel -> M1, M2 not read; V-oracle -> M3 (P5)
not read. P verdict: M1 not readable -> "읽지 못함 (check: ...)"; V-probe failed -> 가르지 못함 (M1, M2 "읽지 않음 (V-probe)", M3 values written as
narrative, the P5 mark not used); P1 opposite -> 거짓 even when M3 is not readable; M3 not readable otherwise -> "읽지 못함 (check: ...)"; then as version 11.
Predictions 30, 31 need M1 readable; 32 needs M3 readable. P3 opposite = D_BC <= 0 (point value) is kept (Designer: 맞음).
Engineer record 52: the F2c config is TRAIN_RUNS/F2c_s0/config.json (TRAIN_RUNS = train_runs/ptc_mech, --train-runs overrides), not RUNS/f2c_s0.
Missing inputs fail instead of being skipped (Lab 2026-12-08): when F2c ran (any eval or gamma file), a missing config.json, c.json, devices.json or
f2b_diag_rule.json, or a number of gamma files other than five, is a record problem; the "devices" of each gamma file must equal devices.json.
When m1.json exists, every m1_<row_s>.npz (mid4 and nine-size rows) must exist and hold its sets, and m1.json "sigma" (when present) must be
-1 for a010 and +1 otherwise. Record problems make the part "읽지 못함"; the script
still writes OUT_JSON, then prints "RECORD PROBLEM: ..." to stderr and exits with code 3.
VERSION 11 (= version 10 084ab1ee plus design 29 (candidate P) and 37-41 (row F2c); replaces
version 10; version 9 is 135250d4, written as 13525d04 in version 10 by mistake).
F2c (37-41): row F2c is a self-fed row like F2a/F2b (RUNS/eval/F2c_s0_e26..30.npz, gate mid4 6.1 + two eye counts, 4.1 mark vs C at 4.2);
divergence RUNS/f2c_s0/status.json ("F2c_s0") or F2C_DIVERGED; skipped = F2C_SKIPPED or devices.json {"skipped": true} -> "하지 않음 (bench 발산)".
Limit record (37.3): RUNS/f2c_s0/gamma_e26..30.json groups.in_range / groups["x4.2"]: s_over_2c, ratio_median, ratio_q99, gamma_share_of_force_median;
s_in, s_out = medians over the five checkpoints; s_in <= 0.01 strict-form test, s_out > 0.05 -> "범위 밖은 제한에 닿음"; device 1 absent -> "제한 없음".
Records: devices.json (devices), config.json (c_file.sha256 must equal sha256 of c.json; devices equal), c.json "c" equal to the c of the gamma files (1e-9);
Engineer's diagnostic reading RUNS/f2c_s0/f2b_diag_rule.json (k_v, k_gamma, k_nonfinite, rule_line, devices; --diag overrides; smoke true or devices
different from the run -> record problem). Any record problem -> "읽지 못함". F (F2c 의 읽기) (37.4) is written beside F (the F2b reading is unchanged):
거짓 = F1 mid4 "작다" or an F opposite, or F2a and F2c both fail; 가르지 못함 (제한에 닿음) = F2c passes and s_in > 0.01; F1 unread -> 가르지 못함;
남는다 (크기를 제한한 이차 형식) = F1 "크게 더한다", F2c passes, s_in <= 0.01, no opposite (sentence of 37.4 with the devices; device 3 phrase);
넓은 꼴만 남는다 = F1 "크게 더한다", F2a passes, F2c known and fails; else 가르지 못함 (skip included). The 4.2 phrase (14.3) from F2c only when
F2c passes and s_out <= 0.05. The diagnostic line is added to the sentence when F2c ran or was skipped. F2c is not in the 16.2b and 34 tables.
P (29): RUNS/p/ (Coder layout 2026-12-08T08:5xZ): checks v_rerun.json, v_accel.json, v_oracle.json ("passed"; false -> 읽지 못함 (check 실패));
V-probe probe_mid4.json / probe_nine.json v_probe {r2_heldout >= 0.80, slope_out in [0.8, 1.2] (every value if several), time_corr_median >= 0.5}
recomputed here (Coder's "passed" copied beside). M1 from m1_<row_s>.npz: phi = -sigma (a_model_w - a_real_w) (sigma -1 for a010, +1 otherwise;
the stored phi compared), steps 4..12; phi_tilde = (sum phi / n) / (sum |a_real_w| / n) over the set's episodes and steps; seed value per seed, row value =
mean of the seed values (B seeds 1-3 epoch 15, note_p_baseline.md); interval: per (condition, set) one default_rng(0), multinomial over the episodes,
the same draws for every row and seed, the ratio recomputed per draw (numerator and denominator), 10,000 draws. P3 interval = (B - C) on the same draws.
k_spring (narrative): least squares through the origin over mid4 a200, a248, a420 with d = |ln(mean Real px / mean Real px at 1.60x)|; Coder's copied.
M2: m2.json rows[row]["a420"] rho_per_episode, beta_per_episode -> medians; beta interval = percentiles of the median over 10,000 index resamples
(default_rng(0)). M3: m3.json rows[row] u_orig, du_w, du_r_mean (narrative e_ind_*, E1_*). Cells: P1 = phi_tilde_B(4.2) > 0 and lo > 0 (opposite: hi <= 0);
P2 = |phi_tilde_B(1.00)| <= 0.25 phi_tilde_B(4.2); P3 = D_BC > 0 and lo > 0 (opposite: D_BC <= 0); P4 = rho median >= 0.5 and beta lo > 0;
P5 = du_w <= -0.5 u_orig and |du_r_mean| < 0.05 (opposite: |du_w| < 0.05). P1-P4 need V-probe (mid4); P5 does not.
Verdict: 거짓 = V-probe passed and (P1 or P5 opposite); 남는다 = V-probe passed and P1-P5 all predicted; P3 alone opposite with the other four predicted ->
"가짜 복원력은 있으나 PT-C 의 이득을 설명하지 못한다" (가르지 못함); V-probe failed -> 가르지 못함; else 가르지 못함. P remains and F remains -> the
29.6 sentence. Narrative: order of phi_tilde (mid4 4.2; nine 4.2 and 0.10), nine-size V-probe. Predictions 29-33 and 37-40 added.
Usage adds [--diag F2B_DIAG_RULE_JSON].
VERSION 10 (= version 9 13525d04 plus design 35, bb6d5d05; replaces version 9): H-LG cells
not in the 34.3 table: LG passes and F2 not read -> 남는다 with "F2 와의 견줌은 F2 를 읽은 뒤"; LG fails and F2 not read -> 가르지 못함 (F2 를 아직 읽지 못함);
LG and F2 fail and T1 not read -> 가르지 못함 (T1 을 아직 읽지 못함); T1 skipped by the 16.3 rule -> 거짓 (1 step 의 KDK 안에서) with the 16.2b caveat;
LG skipped by the 34.4 rule -> "판정 없음 (LG 를 하지 않음)" (not counted as undecided). F2 read = F2a and F2b both known, or one passed.
VERSION 9 (= version 8 d9abead1 plus design 34, 852c5338; replaces version 8): row LG
(RUNS/eval/LG_s0_e26..30.npz, RUNS/lg_s0 for status / host record, r.json {"r", "skipped"}); gate G1-G3 with V-frame (two eye counts); 4.1 mark vs C;
paired mark vs the F2 row (F2b if it passes, else F2a); in-range similarity |mean over the five in-range sizes of ln(E1_LG / E1_F2)| <= 0.10 (E1 of a row = mean over
its five checkpoints); H-LG by the 34.3 table; when H-LG remains, the F sentence gets "질량의 기하로도 같은 몫을 낸다"; predictions 34-36.
VERSION 8 (= version 7 6a80d4f6 plus design 30-33; replaces version 7):
V-frame is eye only (32) with two independent counts (33): Analyst --eye JSON and Engineer results/lab/shared/engineer/vframe_eye2_<ROW>_s0.json (--eye2-dir to
override), both {"checkpoints": {"<ROW>_s0_eNN": {"pass": bool, "frames": {...}}}}; a checkpoint passes when G1-G3 pass and the (agreed) eye pass is true; the row
passes with >= 4 of 5; any checkpoint whose two "pass" differ -> "읽지 못함 (두 눈 셈이 다름)" (unread, not failed); a missing record -> "읽지 못함 (눈 확인 없음)";
frame-mark agreement is narrative; the automatic components count is no longer read. Host accidents (30, 31): RUNS/<row lower>_s0/host_restart.json (absent = none);
host_none true -> the row is "없음 (host)"; count >= 1 with restarted_from_step null -> "host 의 사고로 한 번 처음부터 다시 학습함 (멈춘 step: <row> <steps>)"
is added to the sentences of the candidates that use that row (L, V, R, F, T as listed in the code); a step -> "host 의 사고로 step <n> 에서 다시 시작".
VERSION 7 (= version 6 30a322ce plus design 27, 93670f55; replaces version 6):
rows R1, R1b (RUNS/eval/R1_s0_e26..30.npz, R1b_s0_e26..30.npz, divergence RUNS/r1_s0, RUNS/r1b_s0; gate with V-frame and eye check like F2/T1);
marks (27.2): R1 vs C and R1 vs B with the 4.1 rule; R1b vs R1 and R1b vs E3 with the paired rule (더 옮긴다 = D >= 0.10 and lo > 0; 다르지 않다 = |D| < 0.05
and -0.10 < lo, hi < 0.10; 덜 옮긴다 = D <= -0.10 and hi < 0; else 가르지 못함; same draws as 4.1); a row failing its gate or V-frame:
"읽지 않음 (<행> 의 gate 또는 V-frame)" (values still written). Predictions (27.3): V and F: R1b vs R1 "더 옮긴다"; R: R1 vs C "X 가 더 옮긴다" and
R1b vs E3 "더 옮긴다"; opposite -> 거짓; key rows unchanged. Narrative: Paper's R1 < C, the 2 x 2 u table with G (alternative S). Predictions 24-27 (28 is
read by the recipe split script). VERSION 6 (= version 5 2eb2198b plus design 24, bcb767f3; replaces version 5): when the V-frame
tool check fails for every closing size, the automatic part is dropped and V-frame is the eye check alone (24). The script reads this from
RUNS/vframe/components.json key "auto_used" (false -> eye only; the components counts are then not read even if present). Absent key or true -> as version 5.
VERSION 5 (= version 4 e3c8320f plus design 21, 319a4884; replaces version 4): when E4 is
"X 가 덜 옮긴다" at 4.2, the L sentence gets "국소성, 자리를 옮겨도 같은 계산, 좁은 통로가 함께 바뀌었다"; when E4 fails its gate, the L sentence gets
"(E4 는 parameter 가 B 의 0.55 배인 행)"; E1 narrative LS of E4 from e1.npz ls/E4/s0/<set> when present (mean over episodes and tokens, beside C and B).
VERSION 4 (= version 3 6c522cbd plus Designer [a2ce12] 2026-12-08: when the E5 and E5alt
4.2 marks differ, "(다른 card 판은 <mark>)" is also added to the 5.3 V narrative; replaces version 3).
VERSION 3 (= version 2 93d0d039 plus design 20, 827daea4; replaces version 2):
E5 is dino_pm.npz E5_s0_e14/e15 (the version chosen by the Engineer under 20.5); E5alt_s0_e14/e15, when present, is read the same way and marked vs B as
narrative ("같은 recipe 의 다른 card 판"); RUNS/eval/e5_choice.json (chosen, chosen_card, chosen_torch, alt, alt_card, alt_torch) is copied; when the
chosen E5 was trained outside, the sentence "E5 는 <card> 에서 학습했다 (torch <판>). 평가는 RTX 3090 Ti" is added; when the two versions' 4.2 marks differ,
"다른 card 판은 <mark>" is added to the L and R sentences (the candidates with an E5 prediction). Version 2 text follows.
VERSION 2: sealed reading of the PT-C mechanism test (design results/lab/design/20261208_ptc_mechanism/
design.md e9d4740e, sections 4, 5, 12-17; version 1 pm_read.py 582d7bbf followed 9e5a33c5 and is replaced by this file).
Version 2 adds (Designer [a2ce12] answers 2026-12-08, Coder [e3084a] layout): rows T1q1, T1q8, T1p8 (RUNS/eval/<ROW>_s0_e26..30.npz, divergence
RUNS/<row lower>_s0/status.json or T1_DIVERGED); V-frame for F2a, F2b, T1q1, T1q8, T1p8 (16.1): a run-checkpoint passes when G1-G3 pass and the automatic
V-frame passes (RUNS/vframe/components.npz n/<label>/<size> (10, 3) vs n_real/<size> (10, 3), sizes ind, a060, a160: the share of the 90 frames where the model
count exceeds the Enc-Dec count is <= 0.30); the row passes with >= 4 of 5 such checkpoints AND the eye check (--eye JSON written by the Analyst before the
indicators are opened: {"<ROW>": {"pass": true/false}}); eye missing -> the row is "읽지 못함 (눈 확인 없음)"; eye fail with the count passed ->
"gate 의 수는 넘었으나 V-frame 에서 실패". T1 table (16.2), KDK table replacing the F line "F2a and F2b both fail" (16.2b; T1p8 "하지 않음" when
RUNS/t1q8_s0/m.json has "m" null or "skipped" true), T2 (16.4: rho per seed = mean e2 / mean e1 over episodes and t; marks C vs M, M vs B at a420; one
default_rng(0) per set and comparison, the same episode weights for all models, 10,000 draws), T verdict (16.5), E7 cos cell against the real-trajectory row R
(17.2: C >= 0.8 R and (C drop) - (R drop) <= 0.2 -> predicted; C < 0.5 R -> opposite; R < 0.1 -> "읽지 않음 (실제 궤적의 정렬이 낮음)"), F1 marks only when
R2(b) >= 0.10 and the PCA share of qddot >= 0.50 (17.3, f1.json pca_explained/<data>), F1 mid4 unread -> F undecided unless an opposite, the V sentence of
17.1, predictions 18-23. Text below the next line is version 1's description and still holds where not replaced.
sections 4, 5, 12, 13, 14). It reads the stored arrays itself and applies the design's rules; the producer's report is compared afterwards.

Inputs (file layout from Coder [e3084a], 2026-12-08T03:17Z message; RUNS = runs/ptc_mech)
  stored rows   B: runs/cloth_mid4/eval/dino_mid4.npz labels mid4_s1_e15, mid4_s2_e14/e15, mid4_s3_e14/e15 (13.4: seed values; s1 one checkpoint)
                C: runs/cloth_mid4/eval/PTC_s{0,1,2}_e26..30.npz; M: runs/cloth_mid4/eval/M_s{0,1,2}_e26..30.npz (px/roll/<set>, px/one/<set>, z1, z1/copy)
  new rows      E3, E6, F2a, F2b: RUNS/eval/<ROW>_s0_e26..30.npz (C-like keys); E5, E4: RUNS/eval/dino_pm.npz labels <ROW>_s0_e14, <ROW>_s0_e15 (dino-like keys,
                E1-err from z1_std/<lab>/<set> and z1_std/copy/<set>)
  divergence    RUNS/<row lower>_s0/status.json ("diverged" holds "<ROW>_s0") or RUNS/<row lower>_s0/<ROW>_DIVERGED; E5, E4 under RUNS/e5_train, RUNS/e4_train
  copy          RUNS/eval/copy.npz px/roll/<set> (narrative u)
  E1            RUNS/e1/e1.npz ls/<row>/s<k>/<set> (8, 49); P/C/s<k>/<set>, P_own/C/s<k>/<set>, Q_own/C/s<k>/<set> (8, 49); rows C s0-2, B s1-3, M s0-2;
                sets ind, a248, a420 (key suffix as given; the set key is matched by its last path part)
  E2            RUNS/e2/C_s<k>_<swap|shuffle>.npz px/roll/<set> (n, 13) for the 4.2, 2.48, 2.00 sets
  E7            RUNS/e7/e7.npz cos_dq_p/C/s<k>/<set>, ratio/C/s<k>/<set> (20, 9, 196); cont/<row>/s<k>/<set> (20, 8, 196); RUNS/e7/g.json (narrative)
  F1            RUNS/f1/f1.npz sse/<data>/<form>/<split>, sst/<data>/<form>/<split> (n_eps, 16); data mid4, nine, parabola; form a, a1, b; split test (mid4 also a420)
  shared        lc6p_common.COUNTS (px/<set> Real), lc6p_common.RUNS/stage0/vread.npz (px_pair/<set>)
Missing new-run inputs make the parts that need them "읽지 못함"; nothing is guessed.

Rows (4.1, 13.4). Steps 4..12. P = S(drawn)/S(real); P_EncDec = S(px_pair)/S(real); e = |ln(P_roll/P_EncDec)|; E1-err = mean over episodes of nanmean(z1)/nanmean(copy)
  g = ln(P/P_EncDec) small side, -ln(...) large side; d = |ln(R_s/R_edge)|, edges nine/a060 (small), nine/a160 (large); u = g/d.
  Gate (mid4 6.1) per run-checkpoint on a060, a080, ind, a125, a160: G1 P_EncDec in [0.90, 1.10]; G2 e <= 0.10 (a080, ind, a125), <= 0.20 (a060, a160); G3 E1-err <= 0.80.
  Self-fed new rows pass with >= 4 of 5, teacher-forcing new rows with 2 of 2; divergence = not passed. Stored rows: the reference values of 13.4 (B seeds 1-3).
  Seed value: mean over the seed's checkpoints; ref value: mean of its three seed values. D_X = u(X) - u(ref).
  Interval: per size and quantity (rollout, one step) one default_rng(0): multinomial weights for the out-of-range set first, then its edge set (13.4); the same
  weights for every run-checkpoint of every row; d recomputed per draw; 10,000 draws; 95 % percentiles.
  Marks (4.1, rollout for the verdicts; one step narrative): X 가 덜 옮긴다 = D <= -0.10, hi < 0, u(X) < every ref seed value; X 가 더 옮긴다 = D >= 0.10, lo > 0,
  u(X) > every ref seed value; 다르지 않다 = |D| < 0.05 and min(ref seeds) <= u(X) <= max(ref seeds); else 가르지 못함. A new row that fails its gate:
  "읽지 않음 (<행> 의 gate)". A set with P_EncDec outside [0.90, 1.10]: "읽지 않음 (V-read-D)".
  Pairs: E3-C, E6-M, E4-B, E5-B, F2a-C, F2b-C (14.3); narrative u(E3)-u(C), u(E6)-u(C); sizes 4.2 (verdict), 2.00 and 2.48 (narrative).
E1 (4.2, 13.3): LS per seed = mean of ls over episodes and output tokens; row value = mean of seed values. Difference LS_C - LS_B (and LS_C - LS_M) with one
  default_rng(0) per set and quantity, multinomial over the 8 episodes, the same weights for the six models, 10,000 draws. Marks at a420:
  C 가 더 국소 = diff >= 0.10, lo > 0, every C seed value > every other seed value; C 가 덜 국소 = diff <= -0.10, hi < 0, every C seed < every other seed;
  다르지 않다 = |diff| < 0.05 and -0.10 < lo, hi < 0.10; else 가르지 못함.
  Narrative (12.3): P (mean), P_own - Q_own with interval; "p_i 에 기댐" when P_own > Q_own and the interval's lower end > 0.
E2 (4.3, 13.1): per seed k and variant, D_p2,k = u(swapped C seed k) - u(C seed k) (u from the C seed's mean of five checkpoints vs the swapped file; d from the
  Real counts with an edge draw), one default_rng(0) per variant, seed, size and quantity (out-of-range first, then edge), same weights for both rollouts.
  Seed mark: 더 옮긴다 = D >= 0.10, lo > 0; 다르지 않다 = |D| < 0.05, -0.10 < lo, hi < 0.10; 덜 옮긴다 = D <= -0.10, hi < 0; else 가르지 못함.
  Variant word: 더 옮긴다 = >= 2 seeds 더 옮긴다 and none 다르지 않다 / 덜 옮긴다; 다르지 않다 = >= 2 seeds 다르지 않다 and none 더 옮긴다; else 가르지 못함.
E7 (4.4, 13.2): seed value = median of the whole array of that seed and set; row value = mean of the seed values. cos(Δq, p) cell (V): mean at a420 >= 0.5 and
  (mean at ind - mean at a420) <= 0.2 -> as predicted; mean at a420 < 0.3 -> opposite; else undecided. Continuation cell (V): C - B at a420 >= 0.10 -> as
  predicted; <= 0 -> opposite; else undecided. Intervals (written only): one default_rng(0) per set and quantity, multinomial over the 20 episodes, medians of the
  re-weighted arrays (episodes repeated by their counts), 10,000 draws. Narrative (12.3): (C - B at a420) - (C - B at ind) with interval; "OoD 에서 차가 커짐"
  when positive and lo > 0. M's continuation and the ratio medians are written beside. G (g.json) and the copy u are copied beside (narrative, alternative S).
F1 (14.2): R² per form = 1 - sum(SSE)/sum(SST) over episodes and the 16 dims; ΔR²_vel = R²(b) - R²(a1); one default_rng(0) per data and split, multinomial over
  episodes, 10,000 draws. Marks: 속도 항이 크게 더한다 = Δ >= 0.05 and lo > 0; 속도 항이 작다 = Δ < 0.02 and hi < 0.05; else 가르지 못함.
  Narrative: Δ(mid4 test) - Δ(parabola test) (the two bootstraps paired by draw index), R²(a), R²(a1), R²(b), mid4 a420.
Verdicts (5.1, 5.2, 13.6, 14.3, 14.4). Opposite side: predicted 다르지 않다 -> 더/덜 옮긴다; predicted 더 (덜) 옮긴다 -> 다르지 않다 or the reverse direction;
  E1 -> 다르지 않다 or C 가 덜 국소; E2 -> both variants 다르지 않다; E7 -> the cells' opposite rules. Undecided and unread cells are not counted.
  거짓 = any opposite; 남는다 = the key row (L: E4, V: E3, R: E6) as predicted and no opposite; else 가르지 못함.
  F: 거짓 = F1 mid4 "작다", or F2a and F2b both fail the gate, or an opposite among E3 (더 옮긴다), E6 and E4 (다르지 않다), E2 (any variant 더 옮긴다);
  남는다 = F1 mid4 "크게 더한다", F2b passes, no opposite; 넓은 꼴만 남는다 = F1 mid4 "크게 더한다", F2a passes, F2b fails, no opposite; else 가르지 못함.
  Added phrase when F remains (either form): the F2 row passing the gate (F2b first, else F2a) at 4.2 vs C: 다르지 않다 -> "범위 밖의 이득까지 맞음",
  더 옮긴다 -> "범위 안만 맞음 (그 꼴은 범위 밖의 이득을 내지 않음)", else "범위 밖은 가르지 못함".
  Sentences: 남는다 -> "<X> 후보는 이 시험들과 어긋나지 않는다 (seed 하나)"; 거짓 -> "<X> 후보는 <E...> 과 맞지 않는다 (seed 하나)".
  E5 narrative (5.3): 덜 옮긴다 -> V "넓은 꼴과 맞다"; 다르지 않다 -> V "좁은 꼴과 맞다".
Paper's table (12.2): per cell "맞음 / 맞지 않음 / 읽지 못함" by the stated mapping (narrative); the note "Paper 의 L 로는 맞음" when L is 거짓 only through E5 and/or E3
  and Paper's L cells there match.
Predictions 1-17 (9, 14.7) are read from the above.
Usage: CUDA_VISIBLE_DEVICES= envs/dino_wm/bin/python -I pm_read_v30.py RUNS_DIR OUT_JSON --eye EYE_JSON [--diag F] [--draws N (tests only)]. Prints only "wrote <path>".
"""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "results" / "lc6_patch"))
import lc6p_common as P  # noqa: E402

C = slice(4, 13)
IN = ["nine/a060", "nine/a080", "nine/ind", "nine/a125", "nine/a160"]
G2T = {"nine/a060": 0.20, "nine/a080": 0.10, "nine/ind": 0.10, "nine/a125": 0.10, "nine/a160": 0.20}
OOR = {"nine/a200": "large", "nine/a248": "large", "pr420/a420": "large"}
SZ = {"nine/a200": "2.00", "nine/a248": "2.48", "pr420/a420": "4.2"}
EDGE = {"small": "nine/a060", "large": "nine/a160"}
KS = (26, 27, 28, 29, 30)
E4M = ROOT / "runs" / "cloth_mid4" / "eval"
B_SEEDS = {1: ["mid4_s1_e15"], 2: ["mid4_s2_e14", "mid4_s2_e15"], 3: ["mid4_s3_e14", "mid4_s3_e15"]}
SELF_ROWS = ("E3", "E6", "F2a", "F2b", "T1q1", "T1q8", "T1p8", "R1", "R1b", "LG", "F2c", "E3s1", "E6s1")
SEEDOF = {"E3s1": ("E3", 1), "E6s1": ("E6", 1)}
VF_ROWS = ("F2a", "F2b", "T1q1", "T1q8", "T1p8", "R1", "R1b", "LG", "F2c")
TF_ROWS = ("E5", "E4", "E5alt")
PAIRS = {"E3": "C", "E6": "M", "E4": "B", "E5": "B", "E5alt": "B", "F2a": "C", "F2b": "C", "T1q1": "C", "T1q8": "C", "T1p8": "C", "R1": "C", "LG": "C", "F2c": "C", "E3s1": "C", "E6s1": "M"}
LESS, MORE, SAME, UND, NR = "X 가 덜 옮긴다", "X 가 더 옮긴다", "다르지 않다", "가르지 못함", "읽지 못함"
FALSE, REMAIN, UNDEC, BROAD = "거짓", "남는다", "가르지 못함", "넓은 꼴만 남는다"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def rs(a):
    return np.nansum(np.asarray(a, np.float64)[:, C], 1)


def e1err(z1, cp):
    z1, cp = np.asarray(z1, np.float64)[:, C], np.asarray(cp, np.float64)[:, C]
    r = np.nanmean(z1, 1) / np.nanmean(cp, 1)
    r = r[np.isfinite(r)]
    return float(r.mean()) if len(r) else None


def pct(x):
    x = np.asarray(x, np.float64)
    x = x[np.isfinite(x)]
    return (float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))) if len(x) else (None, None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs")
    ap.add_argument("out")
    ap.add_argument("--draws", type=int, default=10000)
    ap.add_argument("--eye", default=None)
    ap.add_argument("--eye2-dir", default=None)
    ap.add_argument("--diag", default=None)
    ap.add_argument("--train-runs", default=None)
    a = ap.parse_args()
    RUNS, OUT, DRAWS = Path(a.runs), Path(a.out), a.draws
    ins = {}

    def reg(p):
        p = Path(p)
        if p.exists():
            q = p.resolve()
            ins[str(q.relative_to(ROOT)) if str(q).startswith(str(ROOT) + "/") else str(p)] = sha(p)
            return True
        return False

    counts = dict(np.load(P.COUNTS, allow_pickle=False))
    vread = dict(np.load(P.RUNS / "stage0" / "vread.npz", allow_pickle=False))
    reg(P.COUNTS)
    reg(P.RUNS / "stage0" / "vread.npz")
    sets = IN + list(OOR)
    R = {"meta": {"script_sha256": sha(__file__), "design": "e9d4740e (4, 5, 12-17); 29, 37-57 f0e873d3; 58 7b60d90f", "version": 31, "tag": "seed 하나 (예비)", "draws": DRAWS}}

    # ---------------- rows ----------------
    rows = {}   # row -> {"labs": {seed: [lab]}, "data": {lab: {set: {...}}}, "kind": stored/self/tf}

    def load_c(files):
        out = {}
        for lab, f in files.items():
            z = np.load(f, allow_pickle=False)
            out[lab] = {s: {"roll": z[f"px/roll/{s}"], "one": z[f"px/one/{s}"], "z1": z[f"z1/{s}"], "cp": z[f"z1/copy/{s}"]} for s in sets}
        return out

    def load_d(f, labs):
        z = np.load(f, allow_pickle=False)
        return {lab: {s: {"roll": z[f"px/roll_shared/{lab}/{s}"], "one": z[f"px/one_shared/{lab}/{s}"], "z1": z[f"z1_std/{lab}/{s}"],
                          "cp": z[f"z1_std/copy/{s}"]} for s in sets} for lab in labs}

    dm4 = E4M / "dino_mid4.npz"
    reg(dm4)
    rows["B"] = {"labs": B_SEEDS, "data": load_d(dm4, [l for v in B_SEEDS.values() for l in v]), "kind": "stored"}
    for name, pre in (("C", "PTC"), ("M", "M")):
        files = {f"{name}_s{s}_e{k}": E4M / f"{pre}_s{s}_e{k}.npz" for s in (0, 1, 2) for k in KS}
        for f in files.values():
            reg(f)
        rows[name] = {"labs": {s: [f"{name}_s{s}_e{k}" for k in KS] for s in (0, 1, 2)}, "data": load_c(files), "kind": "stored"}
    status = {}
    for row in SELF_ROWS:
        base, sd0 = SEEDOF.get(row, (row, 0))
        files = {f"{base}_s{sd0}_e{k}": RUNS / "eval" / f"{base}_s{sd0}_e{k}.npz" for k in KS}
        d = RUNS / f"{base.lower()}_s{sd0}"
        div = (d / f"{base}_DIVERGED").exists() or (row.startswith("T1") and (d / "T1_DIVERGED").exists()) or (row == "F2c" and (d / "F2C_DIVERGED").exists())
        sj = d / "status.json"
        if sj.exists():
            reg(sj)
            div = div or f"{base}_s{sd0}" in json.load(open(sj)).get("diverged", [])
        have = [f for f in files.values() if f.exists()]
        for f in have:
            reg(f)
        hr = d / "host_restart.json"
        hrec = json.load(open(hr)) if reg(hr) else None
        status[row] = {"diverged": div, "files": len(have), "host_restart": hrec}
        if row == "F2c":
            dj = d / "devices.json"
            status[row]["skipped"] = (d / "F2C_SKIPPED").exists() or bool(dj.exists() and json.load(open(dj)).get("skipped"))
        if hrec and hrec.get("host_none"):
            status[row]["host_none"] = True
            continue
        if len(have) == 5 and not div:
            rows[row] = {"labs": {0: list(files)}, "data": load_c(files), "kind": "self"}
    dpm = RUNS / "eval" / "dino_pm.npz"
    tf_bad = []
    if (RUNS / "eval" / "tf").is_dir() and any((RUNS / "eval" / "tf").glob("*.npz")) and not dpm.exists():
        tf_bad.append("eval/tf 의 평가 file 이 있는데 collect 의 eval/dino_pm.npz 가 없음")
    if reg(dpm):
        zf = np.load(dpm, allow_pickle=False).files
    else:
        zf = []
    for row in TF_ROWS:
        labs = [f"{row}_s0_e14", f"{row}_s0_e15"]
        d = RUNS / f"{row.lower()}_train"
        div = (d / f"{row}_DIVERGED").exists() if row != "E5alt" else False
        sj = d / "status.json"
        if sj.exists() and row != "E5alt":
            reg(sj)
            div = div or f"{row}_s0" in json.load(open(sj)).get("diverged", [])
        have = all(f"px/roll_shared/{l}/nine/ind" in zf for l in labs)
        status[row] = {"diverged": div, "files": 2 if have else 0}
        if have and not div:
            rows[row] = {"labs": {0: labs}, "data": load_d(dpm, labs), "kind": "tf"}
    R["new_row_status"] = status

    n = {s: len(rows["C"]["data"]["C_s0_e26"][s]["roll"]) for s in sets}
    rr = {s: rs(np.asarray(counts[f"px/{s}"], np.float64)[: n[s]]) for s in sets}
    rp = {s: rs(np.asarray(vread[f"px_pair/{s}"], np.float64)[: n[s]]) for s in sets}
    Penc = {s: float(rp[s].sum() / rr[s].sum()) for s in sets}
    R["P_EncDec"] = Penc

    def cut(x, s):
        return rs(x)[: n[s]]

    # gates
    gate = {}
    for row, rec in rows.items():
        for lab, dd in rec["data"].items():
            g1 = all(0.90 <= Penc[s] <= 1.10 for s in IN)
            ee = {s: abs(math.log(cut(dd[s]["roll"], s).sum() / rr[s].sum() / Penc[s])) for s in IN}
            g2 = all(ee[s] <= G2T[s] for s in IN)
            e1v = {s: e1err(dd[s]["z1"], dd[s]["cp"]) for s in IN}
            g3 = all(e1v[s] is not None and e1v[s] <= 0.80 for s in IN)
            gate[lab] = {"G1": g1, "G2": g2, "G3": g3, "e": ee, "E1err": e1v, "pass": g1 and g2 and g3}
    # V-frame by two independent eye counts (32, 33); the automatic part is not used
    eye1 = {}
    if a.eye and reg(a.eye):
        eye1 = json.load(open(a.eye))
    eye2_dir = Path(a.eye2_dir) if a.eye2_dir else ROOT / "results" / "lab" / "shared" / "engineer"
    eye2, eye_cmp = {}, {}
    row_pass, gate_note = {}, {}
    for row in SELF_ROWS + TF_ROWS:
        if row not in rows:
            row_pass[row] = False
            continue
        labs = rows[row]["labs"][0]
        if row in VF_ROWS:
            f2 = eye2_dir / f"vframe_eye2_{row}_s0.json"
            e2 = json.load(open(f2)) if reg(f2) else {}
            eye2[row] = {"file": str(f2), "locked_utc": e2.get("locked_utc")}
            c1 = eye1.get(row, {}).get("checkpoints", {})
            c2 = e2.get("checkpoints", {})
            p1 = {l: c1.get(l, {}).get("pass") for l in labs}
            p2 = {l: c2.get(l, {}).get("pass") for l in labs}
            fr_same = fr_all = 0
            for l in labs:
                for fk, fv in (c1.get(l, {}).get("frames") or {}).items():
                    m2 = ((c2.get(l, {}).get("frames") or {}).get(fk) or {}).get("mark")
                    if m2 is not None and isinstance(fv, dict) and fv.get("mark") is not None:
                        fr_all += 1
                        fr_same += int(m2 == fv.get("mark"))
            eye_cmp[row] = {"analyst": p1, "engineer": p2, "frame_mark_agreement (서술)": (fr_same / fr_all) if fr_all else None, "frames_compared": fr_all}
            kg = sum(bool(gate[l]["pass"]) for l in labs)
            if any(v is None for v in p1.values()) or any(v is None for v in p2.values()):
                row_pass[row] = False
                gate_note[row] = "읽지 못함 (눈 확인 없음)"
            elif any(bool(p1[l]) != bool(p2[l]) for l in labs):
                row_pass[row] = False
                gate_note[row] = "읽지 못함 (두 눈 셈이 다름)"
            else:
                k = sum(bool(gate[l]["pass"] and p1[l]) for l in labs)
                row_pass[row] = k >= 4
                if kg >= 4 and k < 4:
                    gate_note[row] = "gate 의 수는 넘었으나 V-frame 에서 실패"
        else:
            k = sum(gate[l]["pass"] for l in labs)
            row_pass[row] = k >= 4 if row in SELF_ROWS else k == 2
    R["gate"] = {"vframe": "eye only (32), two counts (33)", "rows": row_pass, "notes": gate_note, "per_checkpoint": gate, "eye_compare": eye_cmp, "eye2_files": eye2}

    # u per run-checkpoint, point and weighted
    def u_of(px, s, Wo=None, We=None):
        side = OOR[s]
        ed = EDGE[side]
        so = cut(px, s)
        if Wo is None:
            Ps, Qs, Rs, Re = so.sum() / rr[s].sum(), Penc[s], rr[s].mean(), rr[ed].mean()
        else:
            Ps = (Wo @ so) / (Wo @ rr[s])
            Qs = (Wo @ rp[s]) / (Wo @ rr[s])
            Rs, Re = (Wo @ rr[s]) / len(so), (We @ rr[ed]) / len(rr[ed])
        sg = 1.0 if side == "small" else -1.0
        return sg * np.log(Ps / Qs) / np.abs(np.log(Rs / Re))

    def row_value(row, s, q, Wo=None, We=None):
        rec = rows[row]
        sv = {sd: np.mean([u_of(rec["data"][l][s][q], s, Wo, We) for l in labs], 0) for sd, labs in rec["labs"].items()}
        return np.mean(list(sv.values()), 0), sv

    def mark(D, lo, hi, ux, refseeds):
        if D <= -0.10 and hi < 0 and all(ux < v for v in refseeds):
            return LESS
        if D >= 0.10 and lo > 0 and all(ux > v for v in refseeds):
            return MORE
        if abs(D) < 0.05 and min(refseeds) <= ux <= max(refseeds):
            return SAME
        return UND

    comp = {}
    for s in OOR:
        rec = {"size": SZ[s], "P_EncDec": Penc[s], "V-read-D": 0.90 <= Penc[s] <= 1.10}
        for q in ("roll", "one"):
            rng = np.random.default_rng(0)
            no, ne = n[s], len(rr[EDGE[OOR[s]]])
            Wo = rng.multinomial(no, np.full(no, 1 / no), size=DRAWS).astype(np.float64)
            We = rng.multinomial(ne, np.full(ne, 1 / ne), size=DRAWS).astype(np.float64)
            pv, bv = {}, {}
            for row in rows:
                v, sv = row_value(row, s, q)
                pv[row] = {"u": float(v), "seed_values": {str(k): float(x) for k, x in sv.items()}}
                bv[row] = row_value(row, s, q, Wo, We)[0]
            out = {"values": pv}
            for x, ref in list(PAIRS.items()) + [("E3 vs C (서술)", None), ("E6 vs C (서술)", None), ("R1 vs B", "B")]:
                xr, rf = (x.split()[0], ref) if ref else (x.split()[0], "C")
                key = x if ref else x
                if xr not in rows:
                    if status.get(xr, {}).get("host_none"):
                        out[key] = {"mark": "없음 (host)"}
                    elif status.get(xr, {}).get("diverged"):
                        out[key] = {"mark": f"읽지 않음 ({xr} 의 학습 발산)"}
                    else:
                        out[key] = {"mark": f"읽지 않음 ({xr} 의 gate)" if status.get(xr, {}).get("files") else NR}
                    continue
                D = pv[xr]["u"] - pv[rf]["u"]
                lo, hi = pct(bv[xr] - bv[rf])
                refseeds = list(pv[rf]["seed_values"].values())
                if str(gate_note.get(xr, "")).startswith("읽지 못함"):
                    mk = NR
                elif not row_pass[xr]:
                    mk = f"읽지 않음 ({xr} 의 gate 또는 V-frame)" if xr in ("R1", "R1b") else f"읽지 않음 ({xr} 의 gate)"
                elif not rec["V-read-D"]:
                    mk = "읽지 않음 (V-read-D)"
                else:
                    mk = mark(D, lo, hi, pv[xr]["u"], refseeds)
                out[key] = {"ref": rf, "D": D, "lo": lo, "hi": hi, "mark": mk}
            f2ref = "F2b" if row_pass.get("F2b") else ("F2a" if row_pass.get("F2a") else None)
            pairs2 = {"R1b vs R1": ("R1b", "R1"), "R1b vs E3": ("R1b", "E3")}
            if f2ref:
                pairs2["LG vs F2"] = ("LG", f2ref)
            for key, (xr, rf) in pairs2.items():
                if xr not in rows or rf not in rows:
                    out[key] = {"mark": NR}
                    continue
                D = pv[xr]["u"] - pv[rf]["u"]
                lo, hi = pct(bv[xr] - bv[rf])
                bad = [r for r in (xr, rf) if not row_pass[r]]
                unk = [r for r in (xr, rf) if str(gate_note.get(r, "")).startswith("읽지 못함")]
                if unk:
                    mk = NR
                elif bad:
                    mk = f"읽지 않음 ({', '.join(bad)} 의 gate 또는 V-frame)"
                elif not rec["V-read-D"]:
                    mk = "읽지 않음 (V-read-D)"
                elif D >= 0.10 and lo > 0:
                    mk = "더 옮긴다"
                elif abs(D) < 0.05 and lo > -0.10 and hi < 0.10:
                    mk = SAME
                elif D <= -0.10 and hi < 0:
                    mk = "덜 옮긴다"
                else:
                    mk = UND
                out[key] = {"D": D, "lo": lo, "hi": hi, "mark": mk}
            rec[q] = out
        cp = RUNS / "eval" / "copy.npz"
        if reg(cp):
            z = np.load(cp, allow_pickle=False)
            rec["copy_u_roll (서술)"] = float(u_of(z[f"px/roll/{s}"], s))
        comp[SZ[s]] = rec
    R["rows_4.1"] = comp
    M42 = {x: comp["4.2"]["roll"][x]["mark"] for x in PAIRS}
    P42 = {k: comp["4.2"]["roll"][k]["mark"] for k in ("R1b vs R1", "R1b vs E3", "R1 vs B")}

    # ---------------- CPU rows input (v19): runs/ptc_mech/cpu/<e1|e7|t2>/<row>_s<k>.npz + .json -> the version-18 key layout ----------------
    SETMAP = {"ind": "x1.00", "a248": "x2.48", "a420": "x4.2"}
    CPU = RUNS / "cpu"
    cpu_bad = []

    class KeyDict:
        def __init__(self, d):
            self.d, self.files = d, list(d)

        def __getitem__(self, k):
            return self.d[k]

    def cpu_load(kind, rows_):
        """returns {(row, seed): (npz dict, json dict)} for the files present; a partial set or a missing json is a record problem"""
        have, miss = {}, []
        for r_, sd in rows_:
            nm = r_ if sd is None else f"{r_}_s{sd}"
            fz, fj = CPU / kind / f"{nm}.npz", CPU / kind / f"{nm}.json"
            if fz.exists() and fj.exists():
                reg(fz)
                reg(fj)
                have[(r_, sd)] = (dict(np.load(fz, allow_pickle=False)), json.load(open(fj)))
            else:
                miss.append(f"{kind}/{nm}")
        if have and miss:
            cpu_bad.append(f"{kind}: file 없음 ({', '.join(miss)})")
        return have if not miss else {}

    ROWS9 = [("C", s_) for s_ in (0, 1, 2)] + [("B", s_) for s_ in (1, 2, 3)] + [("M", s_) for s_ in (0, 1, 2)]
    # E1: ls, P, P_own, Q_own per (episode, output token) from J2q / J2p (design 4.2, 12.3, 13.3)
    e1raw = cpu_load("e1", ROWS9)
    e1d, e1_store = {}, {}
    for (r_, sd), (zz, jj) in e1raw.items():
        outs = [int(x) for x in jj.get("outputs", [])]
        if len(outs) != 49:
            cpu_bad.append(f"e1/{r_}_s{sd}: outputs 가 49 개가 아님")
            continue
        nbm = np.zeros((49, 196), bool)
        for i_, o_ in enumerate(outs):
            orow, ocol = divmod(o_, 14)
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    rr2, cc2 = orow + dr, ocol + dc
                    if 0 <= rr2 < 14 and 0 <= cc2 < 14:
                        nbm[i_, rr2 * 14 + cc2] = True
        for st, xs in SETMAP.items():
            kq, kp = f"J2q/{xs}", f"J2p/{xs}"
            if kq not in zz or (r_ == "C" and kp not in zz):
                cpu_bad.append(f"e1/{r_}_s{sd}: {kq if kq not in zz else kp} 없음")
                continue
            jq = np.asarray(zz[kq], np.float64)
            jp = np.asarray(zz[kp], np.float64) if r_ == "C" else np.zeros_like(jq)
            jt = jq + jp
            den = jt.sum(2)
            e1d[f"ls/{r_}/s{sd}/{st}"] = (jt * nbm[None]).sum(2) / den
            if r_ == "C":
                e1d[f"P/C/s{sd}/{st}"] = jp.sum(2) / den
                ii = np.arange(49)
                e1d[f"P_own/C/s{sd}/{st}"] = jp[:, ii, outs] / den
                e1d[f"Q_own/C/s{sd}/{st}"] = jq[:, ii, outs] / den
            if f"LS/{xs}" in zz:
                e1_store[f"{r_}_s{sd}/{st}"] = {"stored LS mean": float(np.mean(zz[f"LS/{xs}"])), "this script LS mean": float(e1d[f"ls/{r_}/s{sd}/{st}"].mean())}
    # E4 (21, narrative) when present
    e4f = CPU / "e1" / "E4_s0.npz"
    if e4f.exists() and (CPU / "e1" / "E4_s0.json").exists() and e1d:
        e4raw = cpu_load("e1", [("E4", 0)])
        for (r_, sd), (zz, jj) in e4raw.items():
            outs = [int(x) for x in jj.get("outputs", [])]
            nbm = np.zeros((49, 196), bool)
            for i_, o_ in enumerate(outs):
                orow, ocol = divmod(o_, 14)
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        if 0 <= orow + dr < 14 and 0 <= ocol + dc < 14:
                            nbm[i_, (orow + dr) * 14 + ocol + dc] = True
            for st, xs in SETMAP.items():
                if f"J2q/{xs}" in zz:
                    jt = np.asarray(zz[f"J2q/{xs}"], np.float64)
                    e1d[f"ls/E4/s0/{st}"] = (jt * nbm[None]).sum(2) / jt.sum(2)
    # E7: per-episode medians (20,) -> arrays for the intervals; seed values from the json "<qty>_seed" (whole-array medians, 13.2)
    Q7 = {"cos_dq_p": "cos_qp", "ratio": "ratio", "cont": "cont"}
    e7raw = cpu_load("e7", ROWS9)
    e7d, e7seed = {}, {}
    rR = cpu_load("e7", [("R", None)]) if (CPU / "e7" / "R.npz").exists() or e7raw else {}
    for (r_, sd), (zz, jj) in list(e7raw.items()) + list(rR.items()):
        for qty, src in Q7.items():
            if r_ in ("B", "M") and qty != "cont":
                continue
            for st, xs in SETMAP.items():
                key = f"{src}/{xs}"
                sv_ = ((jj.get("sets") or {}).get(xs) or {}).get(f"{src}_seed")
                if key not in zz or sv_ is None:
                    cpu_bad.append(f"e7/{r_}{'' if sd is None else f'_s{sd}'}: {key} 또는 {src}_seed 없음")
                    continue
                tag = f"{qty}/R/{st}" if r_ == "R" else f"{qty}/{r_}/s{sd}/{st}"
                e7d[tag] = np.asarray(zz[key], np.float64)
                e7seed[tag] = float(sv_)
    # T2
    t2raw = cpu_load("t2", ROWS9)
    for kind_, raw_ in (("e1", e1raw), ("e7", e7raw), ("t2", t2raw)):
        if (CPU / f"CPU_{kind_}_DONE").exists() and not raw_:
            cpu_bad.append(f"CPU_{kind_}_DONE 이 있는데 {kind_} 를 하나도 읽지 못함")
    t2d = {}
    for (r_, sd), (zz, jj) in t2raw.items():
        for st, xs in SETMAP.items():
            for q_ in ("e1", "e2"):
                if f"{q_}/{xs}" not in zz:
                    cpu_bad.append(f"t2/{r_}_s{sd}: {q_}/{xs} 없음")
                    continue
                t2d[f"{q_}/{r_}/s{sd}/{st}"] = np.asarray(zz[f"{q_}/{xs}"], np.float64)
    R["CPU rows input (v19)"] = {"E1 stored vs this script (서술)": e1_store, "record problems": cpu_bad,
                                 "E7 seed values": "json <qty>_seed (episode x step x token 전체의 중앙값, 13.2); 구간은 episode 중앙값 (20,) 의 뽑기 (서술, 근사)"}

    # ---------------- E1 ----------------
    E1 = {"read": False}
    if e1d:
        z = KeyDict(e1d)

        def getk(pref, setname):
            ks = [k for k in z.files if k.startswith(pref + "/") and k.split("/")[-1] == setname]
            return z[ks[0]] if ks else None

        E1 = {"read": True, "sets": {}}
        for st in ("ind", "a248", "a420"):
            ls = {}
            for row, seeds in (("C", (0, 1, 2)), ("B", (1, 2, 3)), ("M", (0, 1, 2))):
                for sd in seeds:
                    arr = getk(f"ls/{row}/s{sd}", st)
                    if arr is not None:
                        ls[(row, sd)] = np.asarray(arr, np.float64)
            rec = {}
            if len(ls) == 9:
                ne = ls[("C", 0)].shape[0]
                seedv = {f"{r}_s{sd}": float(v.mean()) for (r, sd), v in ls.items()}
                for other in ("B", "M"):
                    rng = np.random.default_rng(0)
                    W = rng.multinomial(ne, np.full(ne, 1 / ne), size=DRAWS).astype(np.float64)
                    cs = [v for (r, _), v in ls.items() if r == "C"]
                    os_ = [v for (r, _), v in ls.items() if r == other]
                    pc = np.mean([v.mean() for v in cs])
                    po = np.mean([v.mean() for v in os_])
                    bc = np.mean([(W @ v.mean(1)) / ne for v in cs], 0)
                    bo = np.mean([(W @ v.mean(1)) / ne for v in os_], 0)
                    diff = float(pc - po)
                    lo, hi = pct(bc - bo)
                    cvals = [v.mean() for v in cs]
                    ovals = [v.mean() for v in os_]
                    if diff >= 0.10 and lo > 0 and min(cvals) > max(ovals):
                        mk = "C 가 더 국소"
                    elif diff <= -0.10 and hi < 0 and max(cvals) < min(ovals):
                        mk = "C 가 덜 국소"
                    elif abs(diff) < 0.05 and lo > -0.10 and hi < 0.10:
                        mk = SAME
                    else:
                        mk = UND
                    rec[f"C - {other}"] = {"LS_C": float(pc), f"LS_{other}": float(po), "diff": diff, "lo": lo, "hi": hi, "mark": mk}
                rec["seed_values"] = seedv
            pn = {}
            for sd in (0, 1, 2):
                Pv, Po, Qo = getk(f"P/C/s{sd}", st), getk(f"P_own/C/s{sd}", st), getk(f"Q_own/C/s{sd}", st)
                if Pv is not None and Po is not None and Qo is not None:
                    pn[sd] = (np.asarray(Pv, np.float64), np.asarray(Po, np.float64), np.asarray(Qo, np.float64))
            if len(pn) == 3:
                ne = pn[0][0].shape[0]
                rng = np.random.default_rng(0)
                W = rng.multinomial(ne, np.full(ne, 1 / ne), size=DRAWS).astype(np.float64)
                dpt = float(np.mean([(po - qo).mean() for _, po, qo in pn.values()]))
                bd = np.mean([(W @ (po - qo).mean(1)) / ne for _, po, qo in pn.values()], 0)
                lo, hi = pct(bd)
                rec["P_narrative (12.3)"] = {"P": float(np.mean([p.mean() for p, _, _ in pn.values()])),
                                             "P_own": float(np.mean([p.mean() for _, p, _ in pn.values()])),
                                             "Q_own": float(np.mean([q.mean() for _, _, q in pn.values()])), "P_own - Q_own": dpt, "lo": lo, "hi": hi,
                                             "p_i 에 기댐": bool(dpt > 0 and lo is not None and lo > 0)}
            e4ls = getk("ls/E4/s0", st)
            if e4ls is not None:
                rec["E4 LS (21 서술)"] = float(np.asarray(e4ls, np.float64).mean())
            E1["sets"][st] = rec
    if E1["read"]:
        E1["-I 단서 (Engineer 57, Designer)"] = "자기 token 항에는 −I 가 들어 있어 9/196 은 기준선으로 읽지 않는다. 판정은 행 사이의 차로 낸다"
    E1_mark = E1.get("sets", {}).get("a420", {}).get("C - B", {}).get("mark", NR) if E1["read"] else NR
    R["E1"] = E1

    # ---------------- E2 (v28: per-checkpoint files C_s<k>_<v>_e<K>.npz, Coder layout; design 54 Delta_s, theta_s, Q5) ----------------
    E2 = {"read": False}
    e2_bad = []
    e2f = {(k, v, K): RUNS / "e2" / f"C_s{k}_{v}_e{K}.npz" for k in (0, 1, 2) for v in ("swap", "shuffle") for K in KS}
    e2have = {key: f for key, f in e2f.items() if f.exists()}
    if (RUNS / "e2" / "C_s0_swap.npz").exists() and not e2have:
        e2_bad.append("e2 에 checkpoint 를 가리지 않은 file 만 있음 (v28 은 C_s<k>_<v>_e<K>.npz 를 읽음)")
    if e2have and len(e2have) != len(e2f):
        e2_bad.append(f"e2 file 이 {len(e2have)} / {len(e2f)} 개")
    if e2have and len(e2have) == len(e2f):
        E2 = {"read": True, "sizes": {}}
        e2z = {}
        for key, f in e2f.items():
            reg(f)
            e2z[key] = np.load(f, allow_pickle=False)
            if "meta" in e2z[key].files:
                mt = json.loads(str(e2z[key]["meta"]))
                psha = mt.get("pair_sha256")
                pf = E4M / f"PTC_s{key[0]}_e{key[2]}.npz"
                if psha is None:
                    e2_bad.append(f"e2 C_s{key[0]}_{key[1]}_e{key[2]} 의 meta 에 pair_sha256 없음")
                elif psha != sha(pf):
                    e2_bad.append(f"e2 C_s{key[0]}_{key[1]}_e{key[2]} 의 pair_sha256 이 짝 file 과 다름")
            else:
                e2_bad.append(f"e2 C_s{key[0]}_{key[1]}_e{key[2]} 에 meta 없음")
        reg(RUNS / "e2" / "v_swap.json")
    if E2["read"] and e2_bad:
        E2 = {"read": False, "why": "읽지 못함 (기록: " + "; ".join(e2_bad[:3]) + ")"}
    if E2["read"]:
        for s in OOR:
            rec = {}
            for v in ("swap", "shuffle"):
                seeds = {}
                for k in (0, 1, 2):
                    if all(f"px/roll/{s}" in e2z[(k, v, K)].files for K in KS) and any(
                            len(e2z[(k, v, K)][f"px/roll/{s}"]) != len(rows["C"]["data"][f"C_s{k}_e{K}"][s]["roll"]) for K in KS):
                        seeds[str(k)] = {"mark": NR}
                        e2_bad.append(f"e2 C_s{k}_{v} 의 px/roll/{s} episode 수가 짝 C file 과 다름")
                        continue
                    if not all(f"px/roll/{s}" in e2z[(k, v, K)].files for K in KS):
                        seeds[str(k)] = {"mark": NR}
                        e2_bad.append(f"e2 C_s{k}_{v} 에 px/roll/{s} 없음")
                        continue
                    labs = rows["C"]["labs"][k]
                    base = lambda Wo=None, We=None: np.mean([u_of(rows["C"]["data"][l][s]["roll"], s, Wo, We) for l in labs], 0)
                    swp = lambda Wo=None, We=None: np.mean([u_of(e2z[(k, v, K)][f"px/roll/{s}"], s, Wo, We) for K in KS], 0)
                    D = float(swp() - base())
                    rng = np.random.default_rng(0)
                    no, ne = n[s], len(rr[EDGE[OOR[s]]])
                    Wo = rng.multinomial(no, np.full(no, 1 / no), size=DRAWS).astype(np.float64)
                    We = rng.multinomial(ne, np.full(ne, 1 / ne), size=DRAWS).astype(np.float64)
                    lo, hi = pct(swp(Wo, We) - base(Wo, We))
                    if D >= 0.10 and lo > 0:
                        mk = "더 옮긴다"
                    elif abs(D) < 0.05 and lo > -0.10 and hi < 0.10:
                        mk = SAME
                    elif D <= -0.10 and hi < 0:
                        mk = "덜 옮긴다"
                    else:
                        mk = UND
                    one = {"u_swapped": float(swp()), "D_p2": D, "lo": lo, "hi": hi, "mark": mk}
                    if v == "swap":
                        # design 54 (narrative + Q5): Delta_s = mean over checkpoints of ln(sum px (가), ck) - ln(sum px C, ck); same episode draws
                        def lnsum(px, s_, W=None):
                            x = cut(px, s_)
                            return np.log(x.sum()) if W is None else np.log(W @ x)
                        dl = float(np.mean([lnsum(e2z[(k, v, K)][f"px/roll/{s}"], s) - lnsum(rows["C"]["data"][f"C_s{k}_e{K}"][s]["roll"], s) for K in KS]))
                        dlb = np.mean([lnsum(e2z[(k, v, K)][f"px/roll/{s}"], s, Wo) - lnsum(rows["C"]["data"][f"C_s{k}_e{K}"][s]["roll"], s, Wo) for K in KS], 0)
                        dlo, dhi = pct(dlb)
                        nn_ = n[s]
                        den = float(np.mean([np.log(rs(rows["C"]["data"][f"C_s{k}_e{K}"]["nine/ind"]["roll"])[:nn_].sum())
                                             - lnsum(rows["C"]["data"][f"C_s{k}_e{K}"][s]["roll"], s) for K in KS]))
                        one.update({"Delta_s (54)": dl, "Delta lo": dlo, "Delta hi": dhi, "theta_s (54, 서술)": (dl / den) if den != 0 else None,
                                    "theta denominator (ln P_C 1.00x - ln P_C this set)": den})
                    seeds[str(k)] = one
                ms = [x["mark"] for x in seeds.values()]
                if ms.count("더 옮긴다") >= 2 and not ({SAME, "덜 옮긴다"} & set(ms)):
                    word = "더 옮긴다"
                elif ms.count(SAME) >= 2 and "더 옮긴다" not in ms:
                    word = SAME
                else:
                    word = UND
                rec[v] = {"seeds": seeds, "word": word, "mean_D_p2": float(np.mean([x["D_p2"] for x in seeds.values() if "D_p2" in x])) if any("D_p2" in x for x in seeds.values()) else None,
                          "mean_u_swapped": float(np.mean([x["u_swapped"] for x in seeds.values() if "u_swapped" in x])) if any("u_swapped" in x for x in seeds.values()) else None}
            E2["sizes"][SZ[s]] = rec
        sw42 = E2["sizes"]["4.2"]["swap"]["seeds"]
        neg = sum(1 for x in sw42.values() if "Delta_s (54)" in x and x["Delta_s (54)"] < 0 and x["Delta hi"] < 0)
        pos = sum(1 for x in sw42.values() if "Delta_s (54)" in x and x["Delta_s (54)"] > 0 and x["Delta lo"] > 0)
        anylo = any("Delta lo" in x and x["Delta lo"] > 0 for x in sw42.values())
        anyhi = any("Delta hi" in x and x["Delta hi"] < 0 for x in sw42.values())
        q5 = "1.00 배 쪽" if (neg >= 2 and not anylo) else ("반대 쪽" if (pos >= 2 and not anyhi) else UND)
        E2["Q5 (54)"] = {"cell": q5, "seeds with Delta<0 and hi<0": neg, "seeds with Delta>0 and lo>0": pos}
    R["E2 record problems"] = e2_bad
    if E2["read"]:
        w = [E2["sizes"]["4.2"][v]["word"] for v in ("swap", "shuffle")]
        E2_cell = "예측대로" if "더 옮긴다" in w else ("반대" if w == [SAME, SAME] else UND)
    else:
        E2_cell = NR
    R["E2"] = E2

    # ---------------- E7 ----------------
    E7 = {"read": False}
    if e7d:
        z = KeyDict(e7d)

        def getk7(pref, st):
            ks = [k for k in z.files if k.startswith(pref + "/") and k.split("/")[-1] == st]
            return np.asarray(z[ks[0]], np.float64) if ks else None

        def wmed(arr, w):
            idx = np.repeat(np.arange(arr.shape[0]), w.astype(int))
            return float(np.nanmedian(arr[idx]))

        E7 = {"read": True, "sets": {}}
        meds = {}
        for st in ("ind", "a248", "a420"):
            rec = {}
            for qty, rws in (("cos_dq_p", (("C", (0, 1, 2)),)), ("ratio", (("C", (0, 1, 2)),)),
                             ("cont", (("C", (0, 1, 2)), ("B", (1, 2, 3)), ("M", (0, 1, 2))))):
                for row, seeds in rws:
                    arrs = [getk7(f"{qty}/{row}/s{sd}", st) for sd in seeds]
                    if any(x is None for x in arrs):
                        continue
                    sv = [e7seed[f"{qty}/{row}/s{sd}/{st}"] for sd in seeds]
                    rng = np.random.default_rng(0)
                    ne = arrs[0].shape[0]
                    W = rng.multinomial(ne, np.full(ne, 1 / ne), size=DRAWS)
                    bd = np.array([np.mean([wmed(x, W[i]) for x in arrs]) for i in range(DRAWS)])
                    lo, hi = pct(bd)
                    meds[(qty, row, st)] = (float(np.mean(sv)), bd)
                    rec[f"{qty}/{row}"] = {"seed_values": sv, "mean": float(np.mean(sv)), "lo": lo, "hi": hi}
            E7["sets"][st] = rec
        for gj in (CPU / "e7" / "g.json", RUNS / "e7" / "g.json"):
            if reg(gj):
                E7["G (서술)"] = json.load(open(gj))
                break
    Rref = {}
    if E7["read"]:
        for qty in ("cos_dq_p", "ratio", "cont"):
            for st in ("ind", "a248", "a420"):
                if f"{qty}/R/{st}" in e7seed:
                    Rref[(qty, st)] = e7seed[f"{qty}/R/{st}"]
        E7["R (17.2)"] = {f"{q}/{st}": v for (q, st), v in Rref.items()}
    if E7["read"] and ("cos_dq_p", "C", "a420") in meds and ("cos_dq_p", "C", "ind") in meds and ("cos_dq_p", "a420") in Rref and ("cos_dq_p", "ind") in Rref:
        c42, cind = meds[("cos_dq_p", "C", "a420")][0], meds[("cos_dq_p", "C", "ind")][0]
        r42, rind = Rref[("cos_dq_p", "a420")], Rref[("cos_dq_p", "ind")]
        if r42 < 0.1:
            E7_cos = "읽지 않음 (실제 궤적의 정렬이 낮음)"
        elif c42 >= 0.8 * r42 and (cind - c42) - (rind - r42) <= 0.2:
            E7_cos = "예측대로"
        elif c42 < 0.5 * r42:
            E7_cos = "반대"
        else:
            E7_cos = UND
        E7["cos cell (17.2)"] = {"C_a420": c42, "C_ind": cind, "R_a420": r42, "R_ind": rind, "cell": E7_cos}
    else:
        E7_cos = NR
    if E7["read"] and ("cont", "C", "a420") in meds and ("cont", "B", "a420") in meds:
        dd = meds[("cont", "C", "a420")][0] - meds[("cont", "B", "a420")][0]
        E7_cont = "예측대로" if dd >= 0.10 else ("반대" if dd <= 0 else UND)
        E7["cont C - B at a420"] = {"diff": dd, "cell": E7_cont}
        if ("cont", "C", "ind") in meds and ("cont", "B", "ind") in meds:
            dind = meds[("cont", "C", "ind")][0] - meds[("cont", "B", "ind")][0]
            bdd = (meds[("cont", "C", "a420")][1] - meds[("cont", "B", "a420")][1]) - (meds[("cont", "C", "ind")][1] - meds[("cont", "B", "ind")][1])
            lo, hi = pct(bdd)
            E7["OoD 차 (12.3 서술)"] = {"value": dd - dind, "lo": lo, "hi": hi, "OoD 에서 차가 커짐": bool(dd - dind > 0 and lo is not None and lo > 0)}
    else:
        E7_cont = NR
    if E7["read"]:
        E7["cells"] = {"cos": E7_cos, "cont": E7_cont}
    R["E7"] = E7

    # ---------------- F1 (input layer v22: RUNS/f1/<cond>.npz + .json, Coder layout pm_f1 6af3f7dc) ----------------
    F1 = {"read": False}
    f1_bad = []
    F1MAP = {("mid4", "test"): ("mid4", "in_range"), ("mid4", "a420"): ("mid4", "x4.2"), ("nine", "test"): ("nine", "nine"),
             ("nine", "a420"): ("nine", "x4.2"), ("parabola", "test"): ("parabola", "ID")}
    f1z, f1j = {}, {}
    for cond in ("mid4", "nine", "parabola"):
        fz, fj = RUNS / "f1_v2" / f"{cond}.npz", RUNS / "f1_v2" / f"{cond}.json"
        if fz.exists() or fj.exists():
            if not (fz.exists() and fj.exists()):
                f1_bad.append(f"f1/{cond}: npz 와 json 가운데 하나가 없음")
                continue
            reg(fz)
            reg(fj)
            jv_ = json.load(open(fj))
            if not str(jv_.get("version", "")).startswith("pm_f1_v2"):
                f1_bad.append(f"f1_v2/{cond}.json 의 version 이 pm_f1_v2 가 아님 (읽지 않음)")
                continue
            f1z[cond], f1j[cond] = dict(np.load(fz, allow_pickle=False)), jv_
    if f1z:
        F1 = {"read": True, "data": {}}
        boots = {}
        for (data, split), (cond, vs) in F1MAP.items():
            if cond not in f1z:
                continue
            zz = f1z[cond]
            need = [f"{vs}/{k}" for k in ("n", "sy", "yy", "sse_a", "sse_a1", "sse_b")]
            if not all(k in zz for k in need):
                if any(k in zz for k in need):
                    f1_bad.append(f"f1/{cond}: {vs} 의 key 가 모자람")
                continue
            nn = np.asarray(zz[f"{vs}/n"], np.float64)
            sy, yy = np.asarray(zz[f"{vs}/sy"], np.float64), np.asarray(zz[f"{vs}/yy"], np.float64)
            sse = {fm: np.asarray(zz[f"{vs}/sse_{fm}"], np.float64) for fm in ("a", "a1", "b")}

            def r2w(fm, W=None):
                if W is None:
                    sst = yy.sum(0) - sy.sum(0) ** 2 / nn.sum()
                    return float(1 - sse[fm].sum() / sst.sum())
                sst = (W @ yy) - (W @ sy) ** 2 / (W @ nn)[:, None]
                return 1 - (W @ sse[fm]).sum(1) / sst.sum(1)

            r2 = {fm: r2w(fm) for fm in ("a", "a1", "b")}
            ne = len(nn)
            rng = np.random.default_rng(0)
            W = rng.multinomial(ne, np.full(ne, 1 / ne), size=DRAWS).astype(np.float64)
            bdel = r2w("b", W) - r2w("a1", W)
            dl = r2["b"] - r2["a1"]
            lo, hi = pct(bdel)
            pca = {"qddot": ((f1j[cond].get("pca") or {}).get("qdd_share"))}
            if r2["b"] < 0.10:
                mk = "읽지 않음 (맞춤의 설명력이 낮음)"
            elif pca.get("qddot") is None or pca["qddot"] < 0.50:
                mk = "읽지 않음 (16 성분이 q̈ 를 설명하지 못함)"
            else:
                mk = "속도 항이 크게 더한다" if (dl >= 0.05 and lo > 0) else ("속도 항이 작다" if (dl < 0.02 and hi < 0.05) else UND)
            boots[(data, split)] = (dl, bdel)
            cb = zz.get(f"{vs}/boot_dR2_vel")
            F1["data"][f"{data}/{split}"] = {"value set": f"{cond}/{vs}", "R2": r2, "dR2_vel": dl, "lo": lo, "hi": hi, "mark": mk, "n_eps": ne,
                                             "pca_explained": pca,
                                             "Coder json (서술)": (f1j[cond].get("values") or {}).get(vs),
                                             "Coder boot 95% (서술)": None if cb is None else pct(np.asarray(cb, np.float64))}
        if ("mid4", "test") in boots and ("parabola", "test") in boots:
            dl = boots[("mid4", "test")][0] - boots[("parabola", "test")][0]
            lo, hi = pct(boots[("mid4", "test")][1] - boots[("parabola", "test")][1])
            F1["cloth mid4 - parabola (서술)"] = {"value": dl, "lo": lo, "hi": hi, "at least 0.03": bool(dl >= 0.03)}
            if reg(RUNS / "f1_v2" / "diff.json"):
                F1["cloth mid4 - parabola (서술)"]["Coder diff.json"] = json.load(open(RUNS / "f1_v2" / "diff.json"))
    if F1.get("read"):
        F1["단서 (50)"] = "F1 의 u 는 frame 으로 들어오는 step 과 떠나는 step 의 action 둘 (각 PCA 8 성분)"
        F1["u_rule (Coder json, 서술)"] = {c_: f1j[c_].get("u_rule") for c_ in f1j}
    if (RUNS / "f1_v2" / "F1_DONE").exists() and not F1.get("data"):
        f1_bad.append("F1_DONE 이 있는데 F1 값 set 을 하나도 읽지 못함")
    F1_mid4 = F1.get("data", {}).get("mid4/test", {}).get("mark", NR) if F1["read"] else NR
    R["F1"] = F1

    # ---------------- T2 (16.4) ----------------
    T2 = {"read": False}
    if t2d:
        z = KeyDict(t2d)

        def gk(pref, st):
            ks = [k for k in z.files if k.startswith(pref + "/") and k.split("/")[-1] == st]
            return np.asarray(z[ks[0]], np.float64) if ks else None

        T2 = {"read": True, "sets": {}}
        for st in ("ind", "a248", "a420"):
            data = {}
            for row, seeds in (("C", (0, 1, 2)), ("M", (0, 1, 2)), ("B", (1, 2, 3))):
                for sd in seeds:
                    a1, a2 = gk(f"e1/{row}/s{sd}", st), gk(f"e2/{row}/s{sd}", st)
                    if a1 is not None and a2 is not None:
                        data[(row, sd)] = (a1, a2)
            if len(data) != 9:
                continue
            rho = {k: float(np.nanmean(v[1]) / np.nanmean(v[0])) for k, v in data.items()}
            rec = {"rho_seed": {f"{r}_s{sd}": x for (r, sd), x in rho.items()},
                   "e1_mean": {r: float(np.mean([np.nanmean(v[0]) for (rr_, _), v in data.items() if rr_ == r])) for r in ("C", "M", "B")},
                   "e2_mean": {r: float(np.mean([np.nanmean(v[1]) for (rr_, _), v in data.items() if rr_ == r])) for r in ("C", "M", "B")}}
            for x, y in (("C", "M"), ("M", "B")):
                rng = np.random.default_rng(0)
                ne = data[("C", 0)][0].shape[0]
                W = rng.multinomial(ne, np.full(ne, 1 / ne), size=DRAWS).astype(np.float64)

                def brho(r):
                    vals = []
                    for (rr_, sd), (a1, a2) in data.items():
                        if rr_ == r:
                            vals.append((W @ np.nanmean(a2, 1)) / (W @ np.nanmean(a1, 1)))
                    return np.mean(vals, 0)

                xs = [v for (r, _), v in rho.items() if r == x]
                ys = [v for (r, _), v in rho.items() if r == y]
                diff = float(np.mean(xs) - np.mean(ys))
                lo, hi = pct(brho(x) - brho(y))
                ptc = {"C": "C 가", "M": "M 이", "B": "B 가"}
                if diff <= -0.10 and hi < 0 and max(xs) < min(ys):
                    mk = f"{ptc[x]} 더 맞다"
                elif diff >= 0.10 and lo > 0 and min(xs) > max(ys):
                    mk = f"{ptc[y]} 더 맞다"
                elif abs(diff) < 0.05 and lo > -0.10 and hi < 0.10:
                    mk = SAME
                else:
                    mk = UND
                rec[f"{x} - {y}"] = {"diff": diff, "lo": lo, "hi": hi, "mark": mk}
            T2["sets"][st] = rec
    T2_mark = T2.get("sets", {}).get("a420", {}).get("C - M", {}).get("mark", NR) if T2["read"] else NR
    R["T2"] = T2

    # ---------------- verdicts ----------------
    def cell(pred, mk):
        """pred in (SAME, LESS, MORE); mk the 4.1 mark -> 예측대로 / 반대 / 세지 않음"""
        if mk in (SAME, LESS, MORE):
            if mk == pred:
                return "예측대로"
            return "반대"
        return "세지 않음"

    e1cell = NR if E1_mark == NR else ("예측대로" if E1_mark == "C 가 더 국소" else ("반대" if E1_mark in (SAME, "C 가 덜 국소") else "세지 않음"))

    def norm(c):
        return {"반대": "반대", "예측대로": "예측대로"}.get(c, "세지 않음")

    def cellp(pred, mk):
        if mk in ("더 옮긴다", SAME, "덜 옮긴다"):
            return "예측대로" if mk == pred else "반대"
        return "세지 않음"

    preds = {
        "L": {"E3": cell(SAME, M42["E3"]), "E6": cell(SAME, M42["E6"]), "E4": cell(LESS, M42["E4"]), "E5": cell(SAME, M42["E5"]), "E1": norm(e1cell)},
        "V": {"E3": cell(MORE, M42["E3"]), "E6": cell(SAME, M42["E6"]), "E4": cell(SAME, M42["E4"]), "E2": norm(E2_cell),
              "E7 cos": norm(E7_cos), "E7 cont": norm(E7_cont), "R1b vs R1": cellp("더 옮긴다", P42["R1b vs R1"])},
        "R": {"E3": cell(SAME, M42["E3"]), "E6": cell(LESS, M42["E6"]), "E4": cell(SAME, M42["E4"]), "E5": cell(SAME, M42["E5"]),
              "R1 vs C": cell(MORE, M42["R1"]), "R1b vs E3": cellp("더 옮긴다", P42["R1b vs E3"])},
    }
    key = {"L": "E4", "V": "E3", "R": "E6"}
    verd, sent = {}, {}
    for h, cells in preds.items():
        opp = [e for e, c in cells.items() if c == "반대"]
        if opp:
            verd[h] = FALSE
            ncpu_ = sum(e in ("E1", "E7 cos", "E7 cont") for e in opp)
            scope_ = ("(cloth mid4, 4.2 배, 저장 checkpoint 세 seed 씩)" if ncpu_ == len(opp)
                      else ("(새 행은 seed 하나, CPU 행은 저장 checkpoint 세 seed 씩)" if ncpu_ else "(seed 하나)"))
            sent[h] = f"{h} 후보는 {', '.join(opp)} 과 맞지 않는다 {scope_}"
        elif cells[key[h]] == "예측대로":
            verd[h] = REMAIN
            sent[h] = f"{h} 후보는 이 시험들과 어긋나지 않는다 (seed 하나)"
        else:
            verd[h] = UNDEC
            sent[h] = f"{h} 후보는 가르지 못함 (seed 하나)"
    fcells = {"E3": cell(MORE, M42["E3"]), "E6": cell(SAME, M42["E6"]), "E4": cell(SAME, M42["E4"]), "E2": norm(E2_cell),
              "R1b vs R1": cellp("더 옮긴다", P42["R1b vs R1"])}
    fopp = [e for e, c in fcells.items() if c == "반대"]

    def known_row(r):
        return bool((status[r]["files"] or status[r]["diverged"]) and not status[r].get("host_none") and not str(gate_note.get(r, "")).startswith("읽지 못함"))

    f2a, f2b = row_pass["F2a"], row_pass["F2b"]
    f2_known = known_row("F2a") and known_row("F2b")
    # T1 table (16.2)
    t1rows = ("T1q1", "T1q8", "F2a", "T1p8")
    mj = RUNS / "t1q8_s0" / "m.json"
    mval = None
    t1_skipped = True  # design 55: T1-q8 and T1-p8 are not done (deadline)
    if reg(mj):
        mm = json.load(open(mj))
        mval = mm.get("m")
    if t1_skipped:
        T1 = {"m": mval, "skipped": True, "line": "T1-q8, T1-p8 을 마감으로 하지 않음 (55)", "T": UNDEC,
              "T1-q1 gate (서술)": (row_pass.get("T1q1") if known_row("T1q1") else NR)}
    elif all(known_row(r) for r in t1rows):
        passed = {r for r in t1rows if row_pass[r]}
        mtxt = f"{mval} substep" if mval else "substep"
        if passed == {"F2a", "T1p8"}:
            line, tv = "힘의 꼴이 몫이다 (F 쪽). T 거짓", FALSE
        elif passed == {"T1q8", "T1p8"}:
            line, tv = f"시간 전개가 몫이다 ({mtxt}). T 남는다", REMAIN
        elif passed == {"T1p8"}:
            line, tv = f"둘 다 몫이다. T 남는다 (p 와 함께일 때, {mtxt})", REMAIN
        elif passed == set(t1rows):
            line, tv = "시간 전개도 힘의 꼴도 이 2 × 2 에서는 실패의 몫이 못 된다 (위치만, 1 step 도 넘음). T 거짓", FALSE
        elif not passed:
            line, tv = "이 2 × 2 의 두 칸 (p, substep) 은 실패를 고치지 못한다. T 거짓", FALSE
        else:
            line, tv = f"가르지 못함 (넘은 칸: {', '.join(sorted(passed))})", UNDEC
        T1 = {"m": mval, "passed": sorted(passed), "line": line, "T": tv,
              "4.2 marks (서술)": {r: M42.get(r) for r in t1rows}}
    else:
        T1 = {"m": mval, "line": NR, "T": NR}
    # F verdict with the KDK table (16.2b) and 17.3
    both_fail = f2_known and not f2a and not f2b
    kdk = None
    if both_fail:
        p8k, q8k = known_row("T1p8"), known_row("T1q8")
        if t1_skipped:
            kdk = (FALSE, "거짓 (1 step 의 KDK 안에서). Hamiltonian 의 KDK 꼴 안에서는 속도에 의존하는 힘도 범위 안을 맞추지 못한다. 속도 항이 없어서인지 KDK 꼴 자체의 몫인지는 이 설계가 가르지 못한다 (T1-p8 은 마감으로 하지 않음)")
        elif p8k and q8k:
            p8, q8 = row_pass["T1p8"], row_pass["T1q8"]
            if p8 and not q8:
                kdk = (UNDEC, "속도에 의존하는 힘은 1 step 의 KDK 아래에서 맞지 않고, 학습 때부터 간격을 나누면 맞는다")
            elif p8 and q8:
                kdk = (UNDEC, "간격을 나누면 위치만의 힘도 맞는다. F2 의 실패는 1 step 적분의 몫이다")
            elif not p8 and not q8:
                kdk = (FALSE, "Hamiltonian 의 KDK 꼴 안에서는 속도에 의존하는 힘도, 간격을 나누는 것도 범위 안을 맞추지 못한다. 속도 항이 없어서인지 KDK 꼴 자체의 몫인지는 이 설계가 가르지 못한다")
            else:
                kdk = (UNDEC, "T1-q8 만 넘음 (16.2b 의 표 밖)")
        else:
            kdk = (NR, "T1-p8, T1-q8 을 아직 읽지 못함")
    F1_unread = F1_mid4 == NR or str(F1_mid4).startswith("읽지 않음")
    if F1_mid4 == "속도 항이 작다" or fopp or (kdk is not None and kdk[0] == FALSE):
        verd["F"] = FALSE
        why = (["F1 cloth mid4"] if F1_mid4 == "속도 항이 작다" else []) + fopp + (["F2a, F2b gate (16.2b)"] if (kdk is not None and kdk[0] == FALSE) else [])
        sent["F"] = f"F 후보는 {', '.join(why)} 과 맞지 않는다 (seed 하나)" + (f". {kdk[1]}" if (kdk is not None and kdk[0] == FALSE) else "")
    elif kdk is not None:
        verd["F"] = UNDEC
        sent["F"] = f"F 후보는 가르지 못함 (seed 하나). {kdk[1]}"
    elif F1_unread:
        verd["F"] = UNDEC
        sent["F"] = f"F 후보는 가르지 못함 (seed 하나, F1 cloth mid4: {F1_mid4})"
    elif F1_mid4 == "속도 항이 크게 더한다" and f2b:
        verd["F"] = REMAIN
        sent["F"] = "F 후보는 이 시험들과 어긋나지 않는다 (seed 하나)"
    elif F1_mid4 == "속도 항이 크게 더한다" and f2a and not f2b and f2_known:
        verd["F"] = BROAD
        sent["F"] = "F 후보는 넓은 꼴만 남는다 (seed 하나)"
    else:
        verd["F"] = UNDEC
        sent["F"] = "F 후보는 가르지 못함 (seed 하나)"
    if T1.get("T") == REMAIN and T1.get("passed") == ["T1p8", "T1q8"]:
        sent["F"] += " (F2 의 판정은 1 step 의 적분 아래에서)"
    add = None
    if verd["F"] in (REMAIN, BROAD):
        r2 = "F2b" if f2b else "F2a"
        m = M42[r2]
        add = {"row": r2, "phrase": "범위 밖의 이득까지 맞음" if m == SAME else ("범위 안만 맞음 (그 꼴은 범위 밖의 이득을 내지 않음)" if m == MORE else "범위 밖은 가르지 못함")}
    # T verdict (16.5)
    if T1.get("T") == FALSE or T2_mark in (SAME, "M 이 더 맞다"):
        verd["T"] = FALSE
    elif T1.get("T") == REMAIN and T2_mark == "C 가 더 맞다":
        verd["T"] = REMAIN
    else:
        verd["T"] = UNDEC
    sent["T"] = {FALSE: "T 후보는 맞지 않는다 (seed 하나)", REMAIN: "T 후보는 이 시험들과 어긋나지 않는다 (seed 하나)", UNDEC: "T 후보는 가르지 못함 (T1 을 마감으로 하지 않음)"}[verd["T"]] + \
        f" (T1: {T1.get('line')}; T2 C 대 M: {T2_mark})"
    e5c = {}
    if reg(RUNS / "eval" / "e5_choice.json"):
        e5c = json.load(open(RUNS / "eval" / "e5_choice.json"))
    e5_bad = []
    if e5c and e5c.get("chosen") not in ("out", "outside", "mm"):
        e5_bad.append(f"e5_choice.json 의 chosen 이 {e5c.get('chosen')!r}")
    if "E5alt" in rows and not e5c:
        e5_bad.append("E5alt 가 있는데 e5_choice.json 이 없음")
    if e5c.get("chosen") in ("out", "outside") and not e5c.get("chosen_card"):
        e5_bad.append("e5_choice.json 에 chosen_card 가 없음")
    if e5c:
        R["E5 run record (20.4, 44)"] = {"chosen": e5c.get("chosen"), "card": e5c.get("chosen_card"), "torch": e5c.get("chosen_torch"),
                                         "eval": "RTX 3090 Ti", "note": "44.2: 판정 문장에 붙이지 않고 run 기록에만 둔다"}
    R["card sentence (44.2)"] = "판정 문장에 card 와 torch 의 말을 넣지 않는다 (사용자의 결정 (사용자 요청), 설계 44.2). E5 의 card 는 run 기록에만"
    R["E5 record problems"] = e5_bad + tf_bad
    if "E5alt" in rows:
        alt = M42.get("E5alt")
        R["E5alt (20.5 서술)"] = {"mark_4.2": alt, "choice": e5c}
        if alt != M42.get("E5"):
            for h in ("L", "R"):
                sent[h] += f" (같은 recipe 의 다른 run 은 {alt})"
    if M42.get("E4") == LESS:
        sent["L"] += ". 국소성, 자리를 옮겨도 같은 계산, 좁은 통로가 함께 바뀌었다"
    elif str(M42.get("E4", "")).startswith("읽지 않음 (E4 의 gate)"):
        sent["L"] += " (E4 는 parameter 가 B 의 0.55 배인 행)"
    # H-LG (34.2, 34.3)
    rj = RUNS / "lg_s0" / "r.json"
    rinfo = json.load(open(rj)) if reg(rj) else None
    lg_skipped = bool(rinfo and (rinfo.get("skipped") or rinfo.get("r") is None))
    f2_pass_any = row_pass.get("F2a") or row_pass.get("F2b")
    f2_both_known = known_row("F2a") and known_row("F2b")
    f2use = "F2b" if row_pass.get("F2b") else ("F2a" if row_pass.get("F2a") else None)
    sim = None
    if "LG" in rows and f2use:
        e1lg = {s_: np.mean([gate[l]["E1err"][s_] for l in rows["LG"]["labs"][0]]) for s_ in IN}
        e1f2 = {s_: np.mean([gate[l]["E1err"][s_] for l in rows[f2use]["labs"][0]]) for s_ in IN}
        lnm = float(np.mean([math.log(e1lg[s_] / e1f2[s_]) for s_ in IN]))
        sim = {"F2 row": f2use, "mean ln(E1_LG/E1_F2)": lnm, "similar": abs(lnm) <= 0.10}
    t1line = str(T1.get("line"))
    rtxt = f" (r = {rinfo.get('r')})" if rinfo and rinfo.get("r") is not None else ""
    if lg_skipped:
        hlg, hs = "판정 없음", "판정 없음 (LG 를 하지 않음, 34.4 의 48 시간 규칙)"
    elif str(gate_note.get("LG", "")).startswith("읽지 못함"):
        hlg, hs = UNDEC, f"가르지 못함 ({gate_note['LG']})"
    elif not known_row("LG"):
        hlg, hs = NR, NR
    elif row_pass["LG"]:
        if f2_pass_any:
            if sim and sim["similar"]:
                hlg, hs = REMAIN, "H-LG 남는다. 속도 의존 항을 질량의 기하로 담을 수 있다 (token 마다의 질량 block 으로)"
            else:
                hlg, hs = REMAIN, f"H-LG 남는다. 범위 안의 차 (ln E1 비 {sim['mean ln(E1_LG/E1_F2)'] if sim else None})"
        elif f2_both_known:
            hlg, hs = REMAIN, "H-LG 남는다. 질량의 기하를 가진 꼴은 넘고 자유 힘의 꼴은 넘지 못했다"
        else:
            hlg, hs = REMAIN, "H-LG 남는다. F2 와의 견줌은 F2 를 읽은 뒤 (35, 잠정)"
    else:
        if f2_pass_any:
            hlg, hs = FALSE, "H-LG 거짓 (token 마다의 질량 block 안에서). 자유 힘이 필요하다 (token 마다의 질량의 기하로는 모자랐다)"
        elif f2_both_known:
            if ("시간 전개가 몫" in t1line) or ("둘 다 몫" in t1line):
                hlg, hs = UNDEC, "가르지 못함. 1 step 의 적분 아래에서 실패"
            elif T1.get("skipped"):
                hlg, hs = FALSE, "H-LG 거짓 (1 step 의 KDK 안에서). Hamiltonian 의 KDK 꼴 안에서는 범위 안을 맞추지 못한다. 속도 항이 없어서인지 KDK 꼴 자체의 몫인지는 이 설계가 가르지 못한다 (T1 은 마감으로 하지 않음)"
            elif T1.get("T") == NR:
                hlg, hs = UNDEC, "가르지 못함 (T1 을 아직 읽지 못함)"
            else:
                hlg, hs = FALSE, "H-LG 거짓 (KDK 꼴 안에서). Hamiltonian 의 KDK 꼴 안에서는 범위 안을 맞추지 못한다. 속도 항이 없어서인지 KDK 꼴 자체의 몫인지는 이 설계가 가르지 못한다"
        else:
            hlg, hs = UNDEC, "가르지 못함 (F2 를 아직 읽지 못함)"
    verd["H-LG"] = hlg
    sent["H-LG"] = (hs + rtxt + " (seed 하나)") if hs != NR else NR
    if hlg == REMAIN:
        sent["F"] += ". 질량의 기하로도 같은 몫을 낸다 (H-LG)"
    R["H-LG (34)"] = {"r.json": rinfo, "similarity": sim, "LG 4.2 mark vs C": M42.get("LG"),
                      "LG vs F2 (paired)": comp["4.2"]["roll"].get("LG vs F2", {}).get("mark")}
    uses = {"L": ("E3", "E6", "E4", "E5", "E3s1", "E6s1"), "V": ("E3", "E6", "E4", "R1b", "R1", "E3s1", "E6s1"),
            "R": ("E3", "E6", "E4", "E5", "R1", "R1b", "E3s1", "E6s1"), "F": ("E3", "E6", "E4", "F2a", "F2b", "R1b", "R1", "E3s1", "E6s1"), "T": ("T1q1", "T1q8", "T1p8", "F2a")}
    host_notes = {}
    for r, st_ in status.items():
        h = st_.get("host_restart")
        if h and not h.get("host_none") and int(h.get("count", 0)) >= 1:
            if h.get("restarted_from_step") is None:
                host_notes[r] = f"host 의 사고로 한 번 처음부터 다시 학습함 (멈춘 step: {r} {', '.join(f'{x:,}' for x in h.get('stopped_steps', []))})"
            else:
                host_notes[r] = f"host 의 사고로 step {h['restarted_from_step']:,} 에서 다시 시작 ({r})"
    for h_, rws in uses.items():
        nts = [host_notes[r] for r in rws if r in host_notes and r in rows]
        if nts:
            sent[h_] += ". " + "; ".join(nts)
    R["host_notes (30, 31)"] = host_notes
    if verd["V"] == REMAIN and M42["E3"] == MORE:
        sent["V"] += ". p 를 빼면 더 옮긴다 (p 입력과 p 의 loss 를 함께 뺌. p 의 loss 만 뺀 C0 도 아홉 크기에서 더 옮겼다)"
    e5n = "V 의 넓은 꼴과 맞다" if M42["E5"] == LESS else ("V 의 좁은 꼴과 맞다" if M42["E5"] == SAME else None)
    if e5n and "E5alt" in rows and M42.get("E5alt") != M42.get("E5"):
        e5n += f" (같은 recipe 의 다른 run 은 {M42.get('E5alt')})"
    # ---------------- F2c (37-41): the strict-form slot read with F2c ----------------
    d2c = RUNS / "f2c_s0"
    devj = json.load(open(d2c / "devices.json")) if reg(d2c / "devices.json") else None
    TR = Path(a.train_runs) if a.train_runs else ROOT / "train_runs" / "ptc_mech"
    cfgp = TR / "F2c_s0" / "config.json"
    cfgj = json.load(open(cfgp)) if reg(cfgp) else None
    cjp = d2c / "c.json"
    cjd = json.load(open(cjp)) if reg(cjp) else None
    cval = None if cjd is None else cjd.get("c")
    f2c_skipped = bool(status.get("F2c", {}).get("skipped"))
    devices = None if (devj is None or devj.get("skipped")) else devj.get("devices")
    rec_bad = []
    f2c_ran = any((RUNS / "eval" / f"F2c_s0_e{k}.npz").exists() or (d2c / f"gamma_e{k}.json").exists() for k in KS)
    if f2c_ran:
        for nm, ok_ in (("config.json (train_runs)", cfgj is not None), ("c.json", cjd is not None), ("devices.json", devj is not None),
                        ("f2b_diag_rule.json", (Path(a.diag) if a.diag else d2c / "f2b_diag_rule.json").exists())):
            if not ok_:
                rec_bad.append(f"{nm} 없음")
    if cfgj is not None and cjd is not None:
        if (cfgj.get("c_file") or {}).get("sha256") != sha(cjp):
            rec_bad.append("config 의 c_file sha 와 c.json 이 다름")
        if devices is not None and cfgj.get("devices") is not None and list(cfgj.get("devices")) != list(devices):
            rec_bad.append("config 와 devices.json 의 장치가 다름")
    dg = {}
    dgp = Path(a.diag) if a.diag else d2c / "f2b_diag_rule.json"
    if reg(dgp):
        dg = json.load(open(dgp))
        if dg.get("smoke"):
            rec_bad.append("진단 기록이 smoke 판")
    devphrase = None
    dev_check = {}
    if devices is not None and dg.get("devices") is not None:
        dd0, rd0 = sorted(int(x) for x in dg["devices"]), sorted(int(x) for x in devices)
        if dd0 == rd0:
            devphrase = f"장치 {', '.join(map(str, rd0))} (진단)"
            vbp = d2c / "f2c_vbench.json"
            if reg(vbp):
                vb = json.load(open(vbp))
                dev_check = {"diagnostic": dd0, "run": rd0, "f2c_vbench": vb}
                if vb.get("added_device") is not None or sorted(int(x) for x in (vb.get("devices") or [])) != rd0:
                    rec_bad.append("기록: 장치 (f2c_vbench 가 장치를 더했다고 적거나 devices 가 run 장치와 다름)")
        else:
            why_bad = []
            if not (3 not in dd0 and rd0 == sorted(dd0 + [3])):
                why_bad.append(f"run 장치 {rd0} 가 진단 장치 {dd0} 에 장치 3 하나를 더한 것이 아님")
            bname = "bench_d" + "".join(map(str, dd0)) + ".json"
            bp = d2c / bname
            bj = json.load(open(bp)) if reg(bp) else None
            if bj is None:
                why_bad.append(f"{bname} 없음")
            elif sorted(int(x) for x in bj.get("devices", [])) != dd0 or bj.get("finite") is not False:
                why_bad.append(f"{bname} 의 장치가 진단 장치와 다르거나, 그 bench 가 유한함 (finite 가 false 가 아님)")
            att = (devj or {}).get("attempts")
            if att is not None:
                hit = [x for x in att if sorted(int(y) for y in x.get("devices", [])) == dd0]
                if not hit or hit[0].get("finite") is not False or hit[0].get("bench") != bname:
                    why_bad.append("devices.json attempts 에 진단 장치의 유한하지 않은 시도가 없거나 bench 이름이 다름")
            vbp = d2c / "f2c_vbench.json"
            vb = json.load(open(vbp)) if reg(vbp) else None
            if vb is None:
                why_bad.append("f2c_vbench.json 없음")
            else:
                dbn = vb.get("diagnosis_bench") or {}
                if sorted(int(x) for x in (vb.get("diagnosis_devices") or [])) != dd0:
                    why_bad.append("f2c_vbench 의 diagnosis_devices 가 진단 장치와 다름")
                if sorted(int(x) for x in (dbn.get("devices") or [])) != dd0 or dbn.get("finite") is not False:
                    why_bad.append("f2c_vbench 의 diagnosis_bench 가 진단 장치가 아니거나 유한함")
                if vb.get("added_device") != 3:
                    why_bad.append("f2c_vbench 의 added_device 가 3 이 아님")
                if sorted(int(x) for x in (vb.get("devices") or [])) != rd0:
                    why_bad.append("f2c_vbench 의 devices 가 run 장치와 다름")
            dev_check = {"diagnostic": dd0, "run": rd0, "bench file": bname, "bench record": bj, "attempts": att, "f2c_vbench": vb, "problems": why_bad}
            if why_bad:
                rec_bad.append("기록: 장치 (" + "; ".join(why_bad) + ")")
            else:
                devphrase = f"진단은 장치 {', '.join(map(str, dd0))}, V-bench 로 장치 3 을 더함"
    gam = {}
    for k in KS:
        gp = d2c / f"gamma_e{k}.json"
        if reg(gp):
            gam[k] = json.load(open(gp))
    lim = {"checkpoints": len(gam), "devices": devices, "c (c.json)": cval}
    s_in = s_out = None
    if f2c_ran and len(gam) != 5:
        rec_bad.append(f"gamma file 이 {len(gam)} 개")
    for k in gam:
        if devices is not None and gam[k].get("devices") is not None and list(gam[k]["devices"]) != list(devices):
            rec_bad.append(f"gamma_e{k} 의 장치가 devices.json 과 다름")
    if len(gam) == 5:
        def gv(grp, key):
            v = [gam[k]["groups"][grp][key] for k in KS]
            return float(np.median(v)), v
        s_in, lim["s_in per checkpoint"] = gv("in_range", "s_over_2c")
        s_out, lim["s_out per checkpoint"] = gv("x4.2", "s_over_2c")
        for grp in ("in_range", "x4.2"):
            lim[f"{grp} (서술)"] = {key: gv(grp, key)[0] for key in ("ratio_median", "ratio_q99", "gamma_share_of_force_median")}
        if cval is not None and any(abs(float(gam[k].get("c")) - float(cval)) > 1e-9 * abs(float(cval)) for k in KS):
            rec_bad.append("gamma file 의 c 와 c.json 이 다름")
    no_limit = devices is not None and 1 not in devices
    lim.update({"s_in (중앙값)": s_in, "s_out (중앙값)": s_out, "제한 없음": no_limit,
                "s_in <= 0.01": True if no_limit else (None if s_in is None else s_in <= 0.01),
                "s_out <= 0.05": True if no_limit else (None if s_out is None else s_out <= 0.05), "record problems": rec_bad})
    f2c_pass, f2c_known = row_pass.get("F2c", False), known_row("F2c")
    devtxt = ", ".join(str(x) for x in devices) if devices else None
    if dg:
        dtxt = f"장치를 고른 진단: k_v {dg.get('k_v')}, k_Γ {dg.get('k_gamma')}, k {dg.get('k_nonfinite')}, 줄 {dg.get('rule_line')}"
        if devphrase:
            dtxt = devphrase + "; " + dtxt
    else:
        dtxt = "장치를 고른 진단의 기록 없음"
    s_ok_in = lim["s_in <= 0.01"]
    if rec_bad:
        fc, fcs = NR, f"읽지 못함 ({'; '.join(rec_bad)})"
    elif F1_mid4 == "속도 항이 작다" or fopp:
        why = (["F1 cloth mid4"] if F1_mid4 == "속도 항이 작다" else []) + fopp
        fc, fcs = FALSE, f"F 후보는 {', '.join(why)} 과 맞지 않는다 (F2c 의 읽기, seed 하나)"
    elif f2c_known and known_row("F2a") and not f2a and not f2c_pass:
        fc, fcs = FALSE, "F 후보는 F2a, F2c gate 과 맞지 않는다 (F2c 의 읽기, seed 하나)"
    elif f2c_pass and s_ok_in is False:
        fc, fcs = "가르지 못함 (제한에 닿음)", "F 후보는 가르지 못함 (제한에 닿음: F2c 는 gate 를 넘었으나 범위 안에서 제한에 자주 닿았다, seed 하나)"
    elif f2c_pass and s_ok_in is None:
        fc, fcs = UNDEC, "F 후보는 가르지 못함 (F2c 의 제한 기록이 없음, seed 하나)"
    elif F1_unread:
        fc, fcs = UNDEC, f"F 후보는 가르지 못함 (F2c 의 읽기, seed 하나, F1 cloth mid4: {F1_mid4})"
    elif F1_mid4 == "속도 항이 크게 더한다" and f2c_pass and s_ok_in:
        fc = "남는다 (크기를 제한한 이차 형식)"
        fcs = f"속도의 이차 형식으로 쓴 힘이, 크기를 범위 안 실제 변화의 99.9 번째 분위수로 묶고 무게를 천천히 올리면 범위 안을 맞춘다 (seed 하나, 예비, 장치 {devtxt})"
        if devices and 3 in devices:
            fcs += ". 속도를 표준화하고 spectral norm 을 넣은 꼴 (spectral norm 은 위 끝 1 의 제한, 39)"
    elif F1_mid4 == "속도 항이 크게 더한다" and f2a and f2c_known and not f2c_pass:
        fc, fcs = BROAD, "F 후보는 넓은 꼴만 남는다 (F2c 의 읽기, seed 하나)"
    else:
        fc = UNDEC
        fcs = "F 후보는 가르지 못함 (F2c 의 읽기, seed 하나" + (", F2c 를 하지 않음 (bench 발산))" if f2c_skipped else ")")
    add_c = None
    if f2c_pass:
        if lim["s_out <= 0.05"] is False:
            add_c = {"row": "F2c", "phrase": "범위 밖은 제한에 닿음"}
        elif lim["s_out <= 0.05"]:
            mk = M42.get("F2c")
            add_c = {"row": "F2c", "phrase": "범위 밖의 이득까지 맞음" if mk == SAME else ("범위 안만 맞음 (그 꼴은 범위 밖의 이득을 내지 않음)" if mk == MORE else "범위 밖은 가르지 못함")}
    elif fc == BROAD:
        mk = M42.get("F2a")
        add_c = {"row": "F2a", "phrase": "범위 밖의 이득까지 맞음" if mk == SAME else ("범위 안만 맞음 (그 꼴은 범위 밖의 이득을 내지 않음)" if mk == MORE else "범위 밖은 가르지 못함")}
    if fc in ("남는다 (크기를 제한한 이차 형식)", BROAD) and add_c:
        fcs += f". 4.2 배: {add_c['phrase']} ({add_c['row']})"
    if f2c_known or f2c_skipped:
        fcs += f" ({dtxt})"
    if "F2c" in host_notes and "F2c" in rows:
        fcs += ". " + host_notes["F2c"]
    verd["F (F2c 의 읽기)"] = fc
    sent["F (F2c 의 읽기)"] = fcs
    R["F2c (37-41)"] = {"device check (47)": dev_check, "record problems": rec_bad, "status": status.get("F2c"), "skipped": f2c_skipped, "gate": f2c_pass, "gate note": gate_note.get("F2c"),
                        "4.2 mark vs C": M42.get("F2c"), "limit (37.3)": lim, "diagnostic (38)": dg, "devices.json": devj, "added phrase": add_c}
    # extra seeds (44.3)
    s1 = {}
    for r0, r1 in (("E3", "E3s1"), ("E6", "E6s1")):
        if r1 in rows or known_row(r1):
            s1[r0] = {"seed 0": M42.get(r0), "seed 1": M42.get(r1), "same": M42.get(r0) == M42.get(r1)}
    for h in ("L", "V", "R", "F", "F (F2c 의 읽기)"):
        for r0, v in s1.items():
            sent[h] += f" ({r0} seed 1 도 같은 표시)" if v["same"] else f" ({r0} seed 1 은 {v['seed 1']})"
    R["extra seeds (44.3)"] = s1
    X48 = {"L": "E1 은 판정 전에 C seed 0 의 값이 두 번 보였다 (Coder 와 Lab 이 CPU 시험에서 episode 하나, Analyst 가 출력 꼴을 보다가 세 set). 규칙은 그 전에 고정됨",
           "V": "E7 은 판정 전에 Analyst 가 C seed 0 의 세 set 값을 보았다 (출력 꼴을 보다가). 규칙은 그 전에 고정됨",
           "T": "T2 는 판정 전에 Analyst 가 C seed 0 의 세 set 값을 보았다 (출력 꼴을 보다가). 규칙은 그 전에 고정됨"}
    for h_, t_ in X48.items():
        sent[h_] += ". " + t_
    if F1.get("read"):
        for h_ in ("F", "F (F2c 의 읽기)"):
            sent[h_] += ". " + F1["단서 (50)"]
    # design 56: F2c reading and H-LG are not judged within the deadline
    R["F2c reading and H-LG before 56 (서술)"] = {"F (F2c 의 읽기)": [verd.get("F (F2c 의 읽기)"), sent.get("F (F2c 의 읽기)")],
                                                "H-LG": [verd.get("H-LG"), sent.get("H-LG")]}
    # design 58: read F2c (37.4) only when its evaluation and V-frame ended by the deadline
    import datetime as _dt
    DL = _dt.datetime(2026, 12, 9, 0, 0, 0, tzinfo=_dt.timezone.utc)

    def _t(x):
        try:
            return _dt.datetime.strptime(str(x).replace("+00:00", "Z"), "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=_dt.timezone.utc)
        except Exception:
            return None
    miss = []
    f2c_done = bool(f2c_skipped or status.get("F2c", {}).get("diverged"))
    if not f2c_done:
        evf = [RUNS / "eval" / f"F2c_s0_e{k}.npz" for k in (26, 27, 28, 29, 30)]
        if not all(f.exists() for f in evf):
            miss.append("평가 file")
        elif max(_dt.datetime.fromtimestamp(f.stat().st_mtime, _dt.timezone.utc) for f in evf) > DL:
            miss.append("평가가 00:00Z 뒤")
        t2 = _t((eye2.get("F2c") or {}).get("locked_utc"))
        if t2 is None:
            miss.append("Engineer 의 눈 셈")
        elif t2 > DL:
            miss.append("Engineer 의 눈 셈이 00:00Z 뒤")
        t1 = _t((eye1.get("F2c") or {}).get("utc"))
        if t1 is None:
            miss.append("Analyst 의 눈 셈")
        elif t1 > DL:
            miss.append("Analyst 의 눈 셈이 00:00Z 뒤")
    f2c_in_time = f2c_done or not miss
    if f2c_in_time:
        _labs = rows["F2c"]["labs"][0] if "F2c" in rows else []
        _v42 = (comp.get("4.2", {}).get("roll", {}).get("values", {}) or {}).get("F2c", {})
        notes58 = []
        if lim.get("s_in <= 0.01") is False:
            notes58.append("s_in > 0.01: 엄격한 꼴의 시험으로 읽지 않음 (37.3)")
        if lim.get("s_out <= 0.05") is False:
            notes58.append("s_out > 0.05: 4.2 배의 덧붙임을 내지 않음 (37.3)")
        R["F2c values (58, 서술)"] = {"gate checkpoints passed (of 5)": sum(bool(gate[l]["pass"]) for l in _labs if l in gate),
                                      "eye counts": eye_cmp.get("F2c"), "row pass": row_pass.get("F2c"), "limit (37.3)": lim,
                                      "s_in": lim.get("s_in (중앙값)"), "s_out": lim.get("s_out (중앙값)"),
                                      "Γ share of force (median, in range / 4.2)": [(lim.get("in_range (서술)") or {}).get("gamma_share_of_force_median"),
                                                                                    (lim.get("x4.2 (서술)") or {}).get("gamma_share_of_force_median")],
                                      "u 4.2": _v42.get("u"), "4.2 mark vs C": M42.get("F2c"), "notes": notes58,
                                      "diverged": status.get("F2c", {}).get("diverged"), "skipped": f2c_skipped}
        sent["F (F2c 의 읽기)"] += " (58: 마감 안에 읽음)"
    else:
        verd["F (F2c 의 읽기)"] = "판정 없음 (마감)"
        sent["F (F2c 의 읽기)"] = f"판정 없음 (마감, 58: {', '.join(miss)} 이 00:00Z 안에 없음)"
    R["F2c in time (58)"] = {"read": f2c_in_time, "missing": miss, "deadline": "2026-12-09T00:00:00Z"}
    if status.get("LG", {}).get("diverged") and sent.get("H-LG") not in (None, NR):
        sent["H-LG"] += ". LG 는 학습 발산 (seed 0)"
    R["verdicts"] = {"E1 sentence (42, 48)": f"E1 (4.2): {E1_mark}. {X48['L']}",
                     "cells": preds, "F cells": fcells, "E1 mark (4.2)": E1_mark, "E2 cell": E2_cell, "E7 cells": {"cos": E7_cos, "cont": E7_cont},
                     "F1 mid4": F1_mid4, "F2 gate": {"F2a": f2a, "F2b": f2b}, "KDK (16.2b)": kdk, "T1 (16.2)": T1, "T2 C vs M (a420)": T2_mark,
                     "verdict": verd, "sentence": sent, "F added phrase": add, "E5 (5.3 서술)": e5n}

    # ---------------- Paper's table (12.2, narrative) ----------------
    def m(x):
        return M42.get(x)

    msr = comp["4.2"]["roll"]["values"].get("M", {}).get("seed_values", {})
    mmin = min(msr.values()) if msr else None

    def sm_or_und(mk):
        return NR if mk in (None, NR) or str(mk).startswith("읽지") else ("맞음" if mk in (SAME, UND) else "맞지 않음")

    def is_(mk, want):
        return NR if mk in (None, NR) or str(mk).startswith("읽지") else ("맞음" if mk == want else "맞지 않음")

    e3 = comp["4.2"]["roll"].get("E3", {})
    e3u = comp["4.2"]["roll"]["values"].get("E3", {}).get("u")
    paper = {
        "E5": {"L 이득": is_(m("E5"), LESS), "V 이득": is_(m("E5"), LESS), "R 없음": sm_or_und(m("E5"))},
        "E4": {"L 큽니다": is_(m("E4"), LESS), "V 작습니다": sm_or_und(m("E4")), "R 작습니다": sm_or_und(m("E4"))},
        "E6": {"L 작습니다": sm_or_und(m("E6")), "V 작습니다": sm_or_und(m("E6")), "R 이득": is_(m("E6"), LESS)},
        "E3": {"L 줄어듭니다": NR if "D" not in e3 or str(m("E3")).startswith("읽지") else ("맞음" if e3["D"] > 0 else "맞지 않음"),
               "V 사라집니다": NR if e3u is None or mmin is None or str(m("E3")).startswith("읽지") else ("맞음" if (m("E3") == MORE and e3u >= mmin) else "맞지 않음"),
               "R 남습니다": is_(m("E3"), SAME)},
        "E1": {"L 자기 자리에 기댐": NR if E1_mark == NR else ("맞음" if E1_mark == "C 가 더 국소" else "맞지 않음"),
               "V p_i 에 기댐": NR if not E1["read"] or "P_narrative (12.3)" not in E1["sets"].get("a420", {}) else ("맞음" if E1["sets"]["a420"]["P_narrative (12.3)"]["p_i 에 기댐"] else "맞지 않음"),
               "R 차이 없음": NR if E1_mark == NR else ("맞음" if E1_mark == SAME else "맞지 않음")},
        "E7": {"V 더 이어지고 OoD 에서 커짐": NR if E7_cont == NR or "OoD 차 (12.3 서술)" not in E7 else ("맞음" if (E7_cont == "예측대로" and E7["OoD 차 (12.3 서술)"]["OoD 에서 차가 커짐"]) else "맞지 않음")},
    }
    if E2["read"]:
        s42 = E2["sizes"]["4.2"]
        anypos = any((s42[v]["mean_D_p2"] or 0) > 0 for v in ("swap", "shuffle"))
        vanish = any(s42[v]["word"] == "더 옮긴다" and mmin is not None and s42[v]["mean_u_swapped"] is not None and s42[v]["mean_u_swapped"] >= mmin for v in ("swap", "shuffle"))
        small = all(s42[v]["word"] == SAME for v in ("swap", "shuffle"))
        paper["E2"] = {"L 줄어듭니다": "맞음" if anypos else "맞지 않음", "V 사라집니다": "맞음" if vanish else "맞지 않음", "R 변화가 적습니다": "맞음" if small else "맞지 않음"}
    else:
        paper["E2"] = {"L 줄어듭니다": NR, "V 사라집니다": NR, "R 변화가 적습니다": NR}
    note = None
    if verd["L"] == FALSE:
        opp = [e for e, c in preds["L"].items() if c == "반대"]
        if set(opp) <= {"E5", "E3"} and all(paper[e][{"E5": "L 이득", "E3": "L 줄어듭니다"}[e]] == "맞음" for e in opp):
            note = "Paper 의 L 로는 맞음"
    R["paper_table (12.2 서술)"] = {"cells": paper, "L note": note}

    # ---------------- candidate P (29): false restoring force, M1-M3 ----------------
    PD = RUNS / "p"
    PROWS = {"mid4": {"B": ["B_s1", "B_s2", "B_s3"], "M": ["M_s0", "M_s1", "M_s2"], "C": ["C_s0", "C_s1", "C_s2"]},
             "nine": {"all9lr": ["all9lr_s1", "all9lr_s2"], "PTC9": ["PTC9_s0", "PTC9_s1"], "RTF": ["RTF_s0", "RTF_s1", "RTF_s2"], "RTFq": ["RTFq_s1"]}}
    PSETS = {"mid4": ["ind", "a200", "a248", "a420"], "nine": ["ind", "a420", "a010"]}
    SIG = {"a010": -1.0}
    PRED_, OPP_, NC_ = "예측대로", "반대", "세지 않음"

    def jl(name):
        f = PD / name
        return json.load(open(f)) if reg(f) else None

    vrerun, vacc, vorc = jl("v_rerun_v2.json"), jl("v_accel.json"), jl("v_oracle.json")
    probes = {c_: jl(f"probe_{c_}.json") for c_ in PSETS}
    m1j, m2j, m3j = jl("m1.json"), jl("m2.json"), jl("m3.json")
    # v26: seeds per design 53 (V-rerun per seed, B and C need >= 2 of 3 seeds, M and nine-size rows >= 1)
    DESIGN_SEEDS = {r_: [int(x.split("_s")[1]) for x in v] for c_ in PROWS.values() for r_, v in c_.items()}
    seeds_bad, row_unread, dropped = [], {}, {}
    sj_ = (m1j or {}).get("seeds")
    if m1j is not None:
        sdz, unr = m1j.get("seeds_design"), (m1j.get("unreadable") or {})
        if vrerun is None:
            seeds_bad.append("v_rerun_v2.json 없음")
        if sj_ is None or sdz is None:
            seeds_bad.append("m1.json 에 seeds 또는 seeds_design 없음")
        else:
            if {r_: [int(x) for x in v] for r_, v in sdz.items()} != DESIGN_SEEDS:
                seeds_bad.append("m1.json seeds_design 이 29.1 과 다름")
            for r_ in sj_:
                if r_ not in DESIGN_SEEDS:
                    seeds_bad.append(f"m1.json seeds 의 모르는 행 {r_}")
            rsum = (vrerun or {}).get("row_summary") or {}
            for r_, dsg in DESIGN_SEEDS.items():
                cond_ = "mid4" if r_ in PROWS["mid4"] else "nine"
                got = [int(x) for x in (sj_.get(r_) or [])]
                miss = [x for x in dsg if x not in got]
                if any(x not in dsg for x in got):
                    seeds_bad.append(f"{r_} 의 seeds 에 29.1 밖의 seed")
                for x in miss:
                    if f"{r_}_s{x}" not in unr:
                        seeds_bad.append(f"{r_}_s{x} 가 빠졌는데 unreadable 에 없음")
                    if vrerun is not None and (rsum.get(f"{r_}_s{x}") or {}).get("readable") is not False:
                        seeds_bad.append(f"{r_}_s{x} 가 빠졌는데 v_rerun_v2 의 readable 이 false 가 아님")
                for x in got:
                    if vrerun is not None and (rsum.get(f"{r_}_s{x}") or {}).get("readable") is not True:
                        seeds_bad.append(f"{r_}_s{x} 를 읽었는데 v_rerun_v2 의 readable 이 true 가 아님")
                PROWS[cond_][r_] = [f"{r_}_s{x}" for x in got]
                if miss:
                    dropped[r_] = (got, miss)
                if len(got) < (2 if r_ in ("B", "C") else 1):
                    row_unread[r_] = "읽지 못함 (check: V-rerun)"
        if m2j is not None and m2j.get("seeds") != sj_:
            seeds_bad.append("m2.json 의 seeds 가 m1.json 과 다름")
        if m3j is not None:
            s3_ = m3j.get("seeds") or {}
            if sj_ is None or set(s3_) != {"B", "M", "C"} or any(s3_.get(r_) != sj_.get(r_) for r_ in ("B", "M", "C")):
                seeds_bad.append("m3.json 의 seeds (B, M, C) 가 m1.json 과 다름")

    def vprobe(pj):
        if pj is None:
            return None, None
        v = pj.get("v_probe", {})
        r2, sl, tc = v.get("r2_heldout"), v.get("slope_out"), v.get("time_corr_median")
        sls = list(sl.values()) if isinstance(sl, dict) else (list(sl) if isinstance(sl, (list, tuple)) else [sl])
        ok = (r2 is not None and r2 >= 0.80) and all(x is not None and 0.8 <= x <= 1.2 for x in sls) and (tc is not None and tc >= 0.5)
        return bool(ok), {"r2_heldout": r2, "slope_out": sl, "time_corr_median": tc, "passed (Coder)": v.get("passed"), "passed (이 script)": bool(ok)}

    vp = {c_: vprobe(probes[c_]) for c_ in PSETS}
    PR = {"V-probe (29.2)": {c_: vp[c_][1] for c_ in PSETS},
          "checks (29.7)": {"V-rerun": None if vrerun is None else True,
                            **{nm: (None if j is None else j.get("passed")) for nm, j in (("V-accel", vacc), ("V-oracle", vorc))}},
          "V-rerun per seed (52, 53)": {"rows unreadable": row_unread, "seeds dropped": {r_: {"read": g_, "dropped": m_} for r_, (g_, m_) in dropped.items()},
                                        "overall passed (Coder, 서술)": (vrerun or {}).get("passed")}}
    chk_missing = [nm for nm, v in PR["checks (29.7)"].items() if v is None]
    chk_fail = [nm for nm, v in PR["checks (29.7)"].items() if v is False]
    bad_m1 = [nm for nm in ("V-rerun", "V-accel") if nm in chk_missing + chk_fail]
    bad_m3 = [nm for nm in ("V-rerun", "V-oracle") if nm in chk_missing + chk_fail]
    # M1 from the raw arrays (phi recomputed from a_model_w and a_real_w; the stored phi is compared)
    raw = {}
    for cond, rws in PROWS.items():
        for row_, seeds in rws.items():
            for sd in seeds:
                f = PD / f"m1_{sd}.npz"
                if not reg(f):
                    continue
                z = np.load(f, allow_pickle=False)
                for st in PSETS[cond]:
                    if f"a_model_w/{st}" not in z.files or f"a_real_w/{st}" not in z.files:
                        continue
                    am = np.asarray(z[f"a_model_w/{st}"], np.float64)[:, C]
                    ar = np.asarray(z[f"a_real_w/{st}"], np.float64)[:, C]
                    ph = -SIG.get(st, 1.0) * (am - ar)
                    dcod = float(np.nanmax(np.abs(ph - np.asarray(z[f"phi/{st}"], np.float64)[:, C]))) if f"phi/{st}" in z.files else None
                    ok, okr = np.isfinite(ph), np.isfinite(ar)
                    raw[(cond, sd, st)] = (np.where(ok, ph, 0).sum(1), ok.sum(1).astype(np.float64), np.where(okr, np.abs(ar), 0).sum(1),
                                           okr.sum(1).astype(np.float64), dcod)

    p_bad = list(seeds_bad)
    if m1j is not None:
        for cond_, rws_ in PROWS.items():
            for sd in [x for v in rws_.values() for x in v]:
                f = PD / f"m1_{sd}.npz"
                if not f.exists():
                    p_bad.append(f"m1_{sd}.npz 없음")
                elif not all(((cond_, sd, st_) in raw) for st_ in PSETS[cond_]):
                    p_bad.append(f"m1_{sd}.npz 에 set 이 모자람")
        for st_, sg_ in (m1j.get("sigma") or {}).items():
            if float(sg_) != SIG.get(st_, 1.0):
                p_bad.append(f"m1.json 의 sigma ({st_}) 가 29.3 과 다름")
        if p_bad:
            bad_m1.append("m1 기록")

    def phit(t, W=None):
        nu, cn, de, dc = t[:4]
        if W is None:
            return float((nu.sum() / cn.sum()) / (de.sum() / dc.sum()))
        return ((W @ nu) / (W @ cn)) / ((W @ de) / (W @ dc))

    m1 = {}
    bootB = {}
    for cond, rws in PROWS.items():
        for st in PSETS[cond]:
            have = [k_ for k_ in raw if k_[0] == cond and k_[2] == st]
            if not have:
                continue
            ne = len(raw[have[0]][0])
            rng = np.random.default_rng(0)
            W = rng.multinomial(ne, np.full(ne, 1 / ne), size=DRAWS).astype(np.float64)
            for row_, seeds in rws.items():
                if row_ in row_unread:
                    m1.setdefault(cond, {}).setdefault(row_, {})[st] = {"mark": row_unread[row_]}
                    continue
                ks = [(cond, sd, st) for sd in seeds]
                if not all(k_ in raw for k_ in ks):
                    m1.setdefault(cond, {}).setdefault(row_, {})[st] = {"mark": NR}
                    continue
                sv = {sd: phit(raw[(cond, sd, st)]) for sd in seeds}
                bv = np.mean([phit(raw[(cond, sd, st)], W) for sd in seeds], 0)
                den = float(np.mean([raw[(cond, sd, st)][2].sum() / raw[(cond, sd, st)][3].sum() for sd in seeds]))
                lo, hi = pct(bv)
                cod = (((m1j or {}).get("rows") or {}).get(row_) or {}).get(st, {}).get("phi_tilde")
                v_ = float(np.mean(list(sv.values())))
                m1.setdefault(cond, {}).setdefault(row_, {})[st] = {
                    "phi_tilde": v_, "lo": lo, "hi": hi, "seed_values": sv, "episodes": ne,
                    "Real |<a_real,w>| mean (분모)": den, "Coder phi_tilde": cod,
                    "Coder 와의 차": None if cod is None else v_ - cod,
                    "max |phi - stored phi|": max((raw[(cond, sd, st)][4] or 0.0) for sd in seeds)}
                if cond == "mid4" and st == "a420":
                    bootB[row_] = bv
    PR["M1 (29.3)"] = m1
    # k_spring (narrative): fit through the origin on mid4 a200, a248, a420 with d from the Real counts
    dmap = {"a200": "nine/a200", "a248": "nine/a248", "a420": "pr420/a420"}
    dd_ = {st: abs(math.log(rr[s_].mean() / rr["nine/a160"].mean())) for st, s_ in dmap.items()}
    if (m1j or {}).get("d"):
        dd_ = {st: float(m1j["d"][st]) for st in dmap if st in m1j["d"]} if all(st in m1j["d"] for st in dmap) else dd_
    ksp = {}
    for row_ in PROWS["mid4"]:
        pts = [(dd_[st], m1.get("mid4", {}).get(row_, {}).get(st, {}).get("phi_tilde")) for st in dmap]
        if all(p_[1] is not None for p_ in pts):
            dv, fv = np.array([p_[0] for p_ in pts]), np.array([p_[1] for p_ in pts])
            kk = float((dv @ fv) / (dv @ dv))
            ss = float(fv @ fv)
            ksp[row_] = {"k": kk, "r2 (원점, 비중심)": (1 - float(((fv - kk * dv) ** 2).sum()) / ss) if ss > 0 else None, "points": [[float(x), float(y)] for x, y in zip(dv, fv)]}
    PR["k_spring (서술)"] = {"이 script": ksp, "Coder": (m1j or {}).get("k_spring")}
    # P3 interval: the same episode draws for B and C, the denominator recomputed per draw
    if "B" in bootB and "C" in bootB:
        dBC = m1["mid4"]["B"]["a420"]["phi_tilde"] - m1["mid4"]["C"]["a420"]["phi_tilde"]
        lBC, hBC = pct(bootB["B"] - bootB["C"])
    else:
        dBC = lBC = hBC = None
    # M2 (B, 4.2), v25: per seed the median over episodes (nan-aware) of rho and beta, the row value the mean over seeds (29.3 row rule,
    # Coder's definition); the beta interval resamples episode indices once per draw for all seeds of the row (episodes are rows 0-19)
    m2 = {}
    for row_ in ("B", "M", "C"):
        if row_ in row_unread:
            m2[row_] = {"mark": row_unread[row_]}
            continue
        sds_ = PROWS["mid4"][row_]
        per = [((((m2j or {}).get("per_seed") or {}).get(sd) or {}).get("a420") or {}) for sd in sds_]
        if m2j is None:
            m2[row_] = {"mark": NR}
            continue
        if not all(p_.get("rho_per_episode") is not None and p_.get("beta_per_episode") is not None for p_ in per):
            p_bad.append(f"m2.json per_seed 에 {row_} 의 seed 값이 모자람")
            m2[row_] = {"mark": NR}
            continue
        rho = [np.asarray([np.nan if x is None else x for x in p_["rho_per_episode"]], np.float64) for p_ in per]
        bet = [np.asarray([np.nan if x is None else x for x in p_["beta_per_episode"]], np.float64) for p_ in per]
        ne_ = len(bet[0])
        if any(len(x) != ne_ for x in rho + bet):
            p_bad.append(f"m2.json {row_} 의 seed 사이 episode 수가 다름")
            m2[row_] = {"mark": NR}
            continue
        rng = np.random.default_rng(0)
        idx = rng.integers(0, ne_, size=(DRAWS, ne_))
        bd_ = np.mean([np.nanmedian(x[idx], 1) for x in bet], 0)
        blo, bhi = pct(bd_)
        rec_ = (((m2j or {}).get("rows") or {}).get(row_) or {}).get("a420") or {}
        m2[row_] = {"rho_median": float(np.mean([np.nanmedian(x) for x in rho])), "beta_median": float(np.mean([np.nanmedian(x) for x in bet])),
                    "seed rho medians": [float(np.nanmedian(x)) for x in rho], "seed beta medians": [float(np.nanmedian(x)) for x in bet],
                    "beta lo": blo, "beta hi": bhi, "episodes per seed": ne_,
                    "Coder": {k_: rec_.get(k_) for k_ in ("rho_median", "beta_median", "beta_ci")}}
    PR["M2 (29.4)"] = m2
    m3 = ((m3j or {}).get("rows") or {})
    PR["M3 (29.5)"] = {r_: m3.get(r_) for r_ in ("B", "M", "C")}
    # cells (29.6)
    vpm = vp["mid4"][0]
    b42 = m1.get("mid4", {}).get("B", {}).get("a420", {})
    b1 = m1.get("mid4", {}).get("B", {}).get("ind", {})
    cells = {}
    if vpm and "phi_tilde" in b42 and not bad_m1:
        cells["P1"] = PRED_ if (b42["phi_tilde"] > 0 and b42["lo"] > 0) else (OPP_ if b42["hi"] <= 0 else NC_)
        cells["P2"] = PRED_ if ("phi_tilde" in b1 and b42["phi_tilde"] > 0 and abs(b1["phi_tilde"]) <= 0.25 * b42["phi_tilde"]) else NC_
        cells["P3"] = NR if "C" in row_unread else NC_ if dBC is None else (PRED_ if (dBC > 0 and lBC > 0) else (OPP_ if dBC <= 0 else NC_))
        mb = m2.get("B", {})
        cells["P4"] = PRED_ if (mb.get("rho_median") is not None and mb["rho_median"] >= 0.5 and mb.get("beta lo") is not None and mb["beta lo"] > 0) else NC_
    else:
        cells.update({k_: NR for k_ in ("P1", "P2", "P3", "P4")})
    mB = {} if "B" in row_unread else (m3.get("B") or {})
    if all(mB.get(k_) is not None for k_ in ("u_orig", "du_w", "du_r_mean")) and not bad_m3:
        if abs(mB["du_w"]) < 0.05:
            cells["P5"] = OPP_
        elif mB["du_w"] <= -0.5 * mB["u_orig"] and abs(mB["du_r_mean"]) < 0.05:
            cells["P5"] = PRED_
        else:
            cells["P5"] = NC_
    else:
        cells["P5"] = NR
    PR["P3 B - C (4.2)"] = {"D": dBC, "lo": lBC, "hi": hBC}
    def ckt(lst):
        return ", ".join(f"{nm} {'실패' if nm in chk_fail else '기록 없음'}" for nm in lst)

    m1_rd = "V-accel" not in chk_fail
    m3_rd = "V-oracle" not in chk_fail
    if p_bad:
        pv_, ps_ = NR, f"읽지 못함 (기록: {'; '.join(p_bad)})"
    elif m1j is None or m3j is None:
        pv_, ps_ = NR, NR
    elif chk_missing:
        pv_, ps_ = NR, f"읽지 못함 (check 기록 없음: {', '.join(chk_missing)})"
    elif "B" in row_unread:
        pv_, ps_ = NR, "읽지 못함 (check: V-rerun, B 의 seed 가 하나 이하로 남음)"
    elif not vpm:
        pv_, ps_ = UNDEC, "P 후보는 가르지 못함 (V-probe 를 넘지 못함, mid4)"
    elif (m1_rd and cells["P1"] == OPP_) or (m3_rd and cells["P5"] == OPP_):
        why = [k_ for k_, rd_ in (("P1", m1_rd), ("P5", m3_rd)) if rd_ and cells[k_] == OPP_]
        pv_, ps_ = FALSE, f"P 후보는 {', '.join(why)} 과 맞지 않는다 (cloth mid4, 4.2 배)"
    elif not m1_rd or not m3_rd:
        parts = (["V-accel 로 P1–P4 를 읽지 못함"] if not m1_rd else []) + (["V-oracle 로 P5 를 읽지 못함"] if not m3_rd else [])
        pv_, ps_ = UNDEC, f"P 후보는 가르지 못함 (check: {'; '.join(parts)})"
    elif "C" in row_unread:
        pv_, ps_ = UNDEC, "P 후보는 가르지 못함 (check: V-rerun, C 로 P3 를 읽지 못함)"
    elif all(cells[k_] == PRED_ for k_ in ("P1", "P2", "P3", "P4", "P5")):
        pv_, ps_ = REMAIN, "P 후보 (가짜 복원력) 는 이 시험들과 어긋나지 않는다 (cloth mid4, 4.2 배)"
    elif cells["P3"] == OPP_ and all(cells[k_] == PRED_ for k_ in ("P1", "P2", "P4", "P5")):
        pv_, ps_ = UNDEC, "가짜 복원력은 있으나 PT-C 의 이득을 설명하지 못한다 (cloth mid4, 4.2 배)"
    else:
        pv_, ps_ = UNDEC, "P 후보는 가르지 못함 (cloth mid4, 4.2 배)"
    if pv_ == REMAIN and verd.get("F") == REMAIN:
        ps_ += ". 속도에 의존하는 힘을 표현하는 꼴이 범위 밖에서 가짜 복원력을 덜 낸다 (F 와 함께, 서술)"
    for r_, (g_, m_) in dropped.items():
        if r_ not in row_unread and pv_ != NR:
            ps_ += f". {r_} 는 seed {', '.join(map(str, g_))} (seed {', '.join(map(str, m_))} 는 V-rerun 에서 빠짐)"
    for r_ in row_unread:
        if r_ not in ("B", "C") and pv_ != NR:
            ps_ += f". {r_} 행은 읽지 못함 (check: V-rerun)"
    verd["P"], sent["P"] = pv_, ps_
    order = {}
    for cond, sts in (("mid4", ["a420"]), ("nine", ["a420", "a010"])):
        for st in sts:
            vals_ = {r_: m1.get(cond, {}).get(r_, {}).get(st, {}).get("phi_tilde") for r_ in PROWS[cond]}
            vals_ = {r_: v for r_, v in vals_.items() if v is not None}
            order[f"{cond} {st}"] = sorted(vals_, key=lambda r_: -vals_[r_])
    PR["order (서술, 큰 것부터)"] = order
    PR["nine sizes V-probe (서술)"] = "M1 읽음" if vp["nine"][0] else "읽지 않음 (V-probe)"
    PR["cells (29.6)"] = cells
    PR["record problems"] = p_bad
    PR["M1, M2 읽기"] = "읽지 않음 (check 또는 기록)" if bad_m1 else ("읽지 않음 (V-probe)" if not vpm else "읽음")
    PR["M3 읽기"] = "읽지 않음 (check)" if bad_m3 else ("값은 서술 (V-probe 를 넘지 못해 P5 의 표시는 판정에 쓰지 않음)" if not vpm else "읽음")
    PR["verdict"], PR["sentence"] = pv_, ps_
    R["P (29)"] = PR
    # ---------------- predictions ----------------
    def known(r):
        return known_row(r)

    p = {}
    p["1"] = all(row_pass[r] for r in ("E3", "E4", "E5", "E6")) if all(known(r) for r in ("E3", "E4", "E5", "E6")) else NR
    for k, (r, want) in {"2": ("E3", MORE), "3": ("E6", LESS), "4": ("E4", LESS), "5": ("E5", SAME)}.items():
        mk = M42[r]
        p[k] = NR if (mk in (NR, None) or str(mk).startswith("읽지")) else mk == want
    p["6"] = NR if E1_mark == NR else E1_mark == "C 가 더 국소"
    p["7"] = NR if not (E7["read"] and ("cos_dq_p", "C", "a420") in meds) else meds[("cos_dq_p", "C", "a420")][0] >= 0.5
    p["8"], p["9"], p["10"] = verd["L"] == REMAIN, verd["V"] == REMAIN, verd["R"] == REMAIN
    p["11"] = all(verd[h] in (FALSE, UNDEC) for h in ("L", "V", "R"))
    p["12"] = NR if F1_unread else F1_mid4 == "속도 항이 크게 더한다"
    pm = F1.get("data", {}).get("parabola/test", {}).get("mark", NR) if F1["read"] else NR
    p["13"] = NR if (pm == NR or str(pm).startswith("읽지 않음")) else pm == "속도 항이 작다"
    p["14"] = row_pass["F2a"] if known("F2a") else NR
    p["15"] = row_pass["F2b"] if known("F2b") else NR
    p["16"] = verd["F"] == REMAIN
    r2 = "F2b" if row_pass["F2b"] else ("F2a" if row_pass["F2a"] else None)
    p["17"] = NR if r2 is None else M42[r2] == SAME
    p["18"] = "읽지 못함 (마감)"
    p["19"] = p["20"] = p["21"] = "읽지 못함 (마감)"
    p["22"] = NR if T2_mark == NR else T2_mark == "C 가 더 맞다"
    p["23"] = "읽지 못함 (마감)"
    p["24"] = row_pass["R1"] if known("R1") else NR
    p["25"] = NR if (M42["R1"] in (NR, None) or str(M42["R1"]).startswith("읽지")) else M42["R1"] == LESS
    p["26"] = NR if (P42["R1b vs R1"] in (NR, None) or str(P42["R1b vs R1"]).startswith("읽지")) else P42["R1b vs R1"] == "더 옮긴다"
    rc = [preds["R"]["R1 vs C"], preds["R"]["R1b vs E3"]]
    p["27"] = True if "반대" in rc else (NR if all(c == "세지 않음" for c in rc) else False)
    p["28"] = "recipe split 의 봉인 script 가 읽는다"
    p["34"] = NR if rinfo is None else (not lg_skipped)
    p["35"] = row_pass["LG"] if known_row("LG") else NR
    p["36"] = NR if verd.get("H-LG") in (NR, "판정 없음") else verd.get("H-LG") == REMAIN
    p["29"] = NR if vp["mid4"][0] is None else vp["mid4"][0]
    for k_, cl in (("30", "P1"), ("31", "P3"), ("32", "P5")):
        p[k_] = NR if (cells.get(cl) in (NR, None) or (bad_m3 if cl == "P5" else bad_m1)) else cells[cl] == PRED_
    p["33"] = NR if verd["P"] == NR else verd["P"] == REMAIN
    st2c = status.get("F2c", {})
    if f2c_skipped or st2c.get("diverged"):
        p["37"] = False
    elif st2c.get("files") == 5:
        p["37"] = True
    else:
        p["37"] = NR
    p["38"] = False if f2c_skipped else (row_pass["F2c"] if known_row("F2c") else NR)
    p["39"] = ("해당 없음 (gate 를 넘지 못함)" if p["38"] is False else NR) if not row_pass.get("F2c") else (NR if lim["s_in <= 0.01"] is None else lim["s_in <= 0.01"])
    p["40"] = NR if verd["F (F2c 의 읽기)"] == NR else verd["F (F2c 의 읽기)"] == "남는다 (크기를 제한한 이차 형식)"
    vals = comp["4.2"]["roll"]["values"]
    R["27.3 서술"] = {"Paper R1 < C (R1 이 C 보다 덜 옮긴다)": NR if p["25"] == NR else p["25"],
                     "2x2 u at 4.2 (alternative S)": {r: vals.get(r, {}).get("u") for r in ("E3", "R1b", "C", "R1")},
                     "G (g.json, copied)": E7.get("G (서술)") if E7.get("read") else None,
                     "marks": P42}
    if r2:
        p["17 row"] = r2
    if not R["F2c in time (58)"]["read"]:
        for k_ in ("37", "38", "39", "40"):
            p[k_] = "읽지 못함 (마감)"
    R["predictions"] = p
    R["inputs_sha256"] = ins
    OUT.write_text(json.dumps(R, indent=1, ensure_ascii=False, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    print("wrote", OUT)
    probs = R["F2c (37-41)"]["record problems"] + R["P (29)"]["record problems"] + R["E5 record problems"] + cpu_bad + f1_bad + R["E2 record problems"]
    if probs:
        print("RECORD PROBLEM: " + "; ".join(probs), file=sys.stderr)
        sys.exit(3)


if __name__ == "__main__":
    main()
