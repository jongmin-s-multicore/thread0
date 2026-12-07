"""Test of the cloth mid4 follow-up evaluation, report and videos: m4_meval.py, m4_report_f.py, m4_videos_f.py, run_m4_f_eval.sh (design
20261207_cloth_mid4_followup 3, 4, 5, 8, 9, 13, 14.3; Lab 2026-12-07; Coder). CPU, small. No value of a run is printed: the report's checks compare values
inside the code and print flags.
  1 the passed files are unchanged (SHA256SUMS_m4_stage1, m4_stage2, m4_c_seed, m4_m, m4_m_v2); run_m4_f_eval.sh passes bash -n; SHA256SUMS_m4_f
  2 m4_meval.py on the CPU (2 episodes per set) with a made-up M run (seed-1 initial weights, C seed 0's config with arm M): the PT-C keys px/roll/<set>,
    px/one/<set>, z1/<set>, z1/copy/<set> for all 17 sets, finite at steps 4..12; label PTM_s1_e30; the rollout of the file is version 2's (proprio_encoder(0))
  3 the report on a made-up eval folder (C seed 1 = C seed 0's files, M seed 0 = C seed 0's files, the rest missing): C seed 0 equals the passed report (13.1);
    seed 1's C marks equal seed 0's; D_form of seed 0 is 0 -> "다르지 않다" (or V-read-D); D_way's marks are D_s's in M's words; H-share = the 5.3 rule on them;
    the size sentences are the two-seed form with "뺀 seed: seed 2 (끝나지 못함)"; V-card; a diverged M seed 0 -> "학습 발산" and H-share "읽지 않음 (M 의 학습 발산)"
  4 the sentence rules: every row of 4.1 and 4.3, 4.2's H-big and its two-seed table, 5.3's H-share, 5.2's D_form mark, 5.4's word
  5 m4_videos_f.py on one episode (nine/ind row 0) with the made-up M run of test 2 and C seed 0 as "seed 1": panels GT | DINO-WM mid4 (B) | M | PT-C mid4 (C),
    seeds B 2 / M 1 / C 1, every mp4 and png named _Bs2_MCs1 and every path in videos.json existing, checks recorded for the M and C panels;
    without the seed-1 files the panels fall back to seed 0
  6 run_m4_f_eval.sh with a fake interpreter: eval refused on a card other than the RTX 3090 Ti; C1 -> m4_eval.py on PTC_s1 into PTC_s1_e26..30.npz, M0 ->
    m4_meval.py on M_s0 into M_s0_e26..30.npz; a diverged M1 skipped; a run without TRAIN_DONE refused; report and videos commands
usage: CUDA_VISIBLE_DEVICES= python3 results/lab/shared/coder/run_test_clean.py -- envs/dino_wm/bin/python -I results/cloth_mid4/tests/test_m4_f.py
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
ROOT = CODE.parents[1]
REAL_PY = ROOT / "envs" / "dino_wm" / "bin" / "python"
REF = ROOT / "train_runs" / "cloth_mid4" / "PTC_s0"
EVAL = ROOT / "runs" / "cloth_mid4" / "eval"
TD = Path(tempfile.mkdtemp(prefix="m4f_"))
FAILS, N = [], [0]

FAKE = r'''#!/usr/bin/env bash
REAL=__REAL__
if [ "$1" = "-c" ]; then
  case "$2" in *get_device_name*) echo "${FAKE_GPU:-NVIDIA GeForce RTX 3090 Ti}"; exit 0 ;; esac
  exec "$REAL" "$@"
fi
exec "$REAL" -c '
import json, os, sys
from pathlib import Path
a = sys.argv[1:]
open(os.environ["FAKE_LOG"], "a").write(json.dumps(a) + "\n")
o = Path(a[a.index("--out") + 1])
if o.suffix == ".npz":
    o.parent.mkdir(parents=True, exist_ok=True); o.write_bytes(b"x")
else:
    o.mkdir(parents=True, exist_ok=True)
    name = {"m4_report_f.py": "m4f_values.json", "m4_videos_f.py": "videos.json"}[Path(a[1]).name]
    (o / name).write_text("{}")
' "$@"
'''


def check(name, cond, detail=""):
    N[0] += 1
    print(("ok   " if cond else "FAIL ") + name + (f"  ({detail})" if detail else ""), flush=True)
    if not cond:
        FAILS.append(name)


def env_sourced():
    src = subprocess.run(["bash", "-c", f'source "{ROOT}/thread0-clothsize/repro/env.sh" >/dev/null 2>&1; env -0'], capture_output=True, text=True)
    e = dict(x.split("=", 1) for x in src.stdout.split("\0") if "=" in x)
    e.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="6")
    return e


def py(args, env, timeout=3600):
    return subprocess.run([str(REAL_PY), "-I"] + [str(x) for x in args], capture_output=True, text=True, env=env, cwd=ROOT / "thread0-clothsize", timeout=timeout)


MAKE_M = r'''
import json, sys, torch
sys.path.insert(0, sys.argv[1])
import m4_mtrain_v2 as T
P, LT, MM = T.setup()
from pathlib import Path
run = Path(sys.argv[2]); run.mkdir(parents=True)
c = json.load(open(sys.argv[3])); c.update(arm="M", seed=1)
json.dump(c, open(run / "config.json", "w"))
torch.save(MM.MModel(1).state_dict(), run / "weights_step61170.pt")
(run / "TRAIN_DONE").write_text("x")
'''

CHECK_ROLL = r'''
import json, sys, numpy as np, torch
sys.path.insert(0, sys.argv[1])
import m4_mtrain_v2 as T
P, LT, MM = T.setup()
import lc6p_eval as E
z = np.load(sys.argv[3], allow_pickle=False)
m = MM.MModel(None); m.load_state_dict(torch.load(sys.argv[2] + "/weights_step61170.pt", map_location="cpu", weights_only=True)); m.eval()
ev = json.load(open(P.EVTOK / "index.json"))
key = "nine/ind"
tok = torch.from_numpy(np.ascontiguousarray(np.load(P.EVTOK / ev["sets"][key]["file"], mmap_mode="r")[0:1][:, P.L.RAW5]))
st = LT.Standardize("PT", torch.device("cpu"))
Zs = st(tok).reshape(1, 13, -1)
_, _, rec = LT.action_table()
import h5py
with h5py.File(P.EVAL_H5, "r") as f:
    raw = f[key]["action"][: P.T_RAW].reshape(1, P.T_RAW, -1)
A = m.action_encoder(E.fs_actions(raw, torch.tensor(rec["mean"]), torch.tensor(rec["std"])))
roll, one = MM.run_batch(m, Zs, A)
import m4_mmodel as V1
r1, _ = V1.run_batch(m, Zs, A)
back = (roll.reshape(9, 196, 384) * st.sd + st.mu).mean(1).float().numpy()
back1 = (r1.reshape(9, 196, 384) * st.sd + st.mu).mean(1).float().numpy()
f = z["roll_mean/" + key][0, 4:]
print("RESULT " + json.dumps({"v2": bool(np.allclose(f, back, rtol=0, atol=1e-5)), "not_v1": bool(not np.allclose(f[1:], back1[1:], rtol=0, atol=1e-7))}))
'''


def result(r):
    for line in r.stdout.splitlines():
        if line.startswith("RESULT "):
            return json.loads(line[7:])
    return None


def main():
    try:
        p = subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS_m4_stage1", "SHA256SUMS_m4_stage2", "SHA256SUMS_m4_c_seed", "SHA256SUMS_m4_m",
                            "SHA256SUMS_m4_m_v2", "SHA256SUMS_m4_f"], cwd=CODE, capture_output=True, text=True)
        b = subprocess.run(["bash", "-n", str(CODE / "run_m4_f_eval.sh")], capture_output=True, text=True)
        sums = (CODE / "SHA256SUMS_m4_f").read_text()
        check("1 passed files unchanged, bash -n, sums", p.returncode == 0 and b.returncode == 0
              and all(f in sums for f in ("m4_meval.py", "m4_report_f.py", "m4_videos_f.py", "run_m4_f_eval.sh", "tests/test_m4_f.py", "README_m4_f.md")), p.stdout)

        env = env_sourced()
        tr = TD / "train"
        r = py(["-c", MAKE_M, CODE, tr / "M_s1", REF / "config.json"], env)
        ev2 = TD / "ev_m"
        r2 = py([CODE / "m4_meval.py", "--run", tr / "M_s1", "--step", "61170", "--out", ev2 / "M_s1_e30.npz", "--device", "cpu", "--max_eps", "2", "--bs", "2",
                 "--workers", "1"], env)
        ok = r.returncode == 0 and r2.returncode == 0
        if ok:
            import numpy as np
            z = np.load(ev2 / "M_s1_e30.npz", allow_pickle=False)
            sets = json.load(open(ROOT / "data_ssd" / "lc6_patch" / "evaltok" / "index.json"))["sets"]
            for s in sets:
                for q in (f"px/roll/{s}", f"px/one/{s}", f"z1/{s}", f"z1/copy/{s}"):
                    x = np.asarray(z[q], np.float64)
                    ok &= x.shape == (2, 13) and bool(np.isfinite(x[:, 4:]).all())
            ok &= json.loads(str(z["meta"]))["label"] == "PTM_s1_e30" and len(sets) == 17
            rr = result(py(["-c", CHECK_ROLL, CODE, tr / "M_s1", ev2 / "M_s1_e30.npz"], env)) or {}
            ok &= rr.get("v2") is True and rr.get("not_v1") is True
        check("2 m4_meval: PT-C keys for 17 sets, finite, label, version 2's rollout", bool(ok), (r.stderr[-300:] + r2.stderr[-500:]) if not ok else "")

        ev3 = TD / "ev_rep"
        ev3.mkdir()
        for f in ("dino_mid4.npz", "dino_mid4.json"):
            os.symlink(EVAL / f, ev3 / f)
        for j in (26, 27, 28, 29, 30):
            for name in (f"PTC_s0_e{j}.npz", f"PTC_s1_e{j}.npz", f"M_s0_e{j}.npz"):
                os.symlink(EVAL / f"PTC_s0_e{j}.npz", ev3 / name)
        runs = TD / "runs"
        runs.mkdir()
        rep = py([CODE / "m4_report_f.py", "--out", TD / "rep1", "--eval", ev3, "--runs", runs], env)
        ok = rep.returncode == 0
        if ok:
            sys.path.insert(0, str(CODE))
            import m4_report_f as RF
            V = json.load(open(TD / "rep1" / "m4f_values.json"))
            ps = V["per_seed"]
            ok &= V["seed0_vs_passed_report"].get("passed") is True
            ok &= ps["1"]["marks"]["C"] == ps["0"]["marks"]["C"]
            ok &= all(m in (RF.SAME, RF.NOREAD) for m in ps["0"]["marks"]["form"].values())
            ok &= all(ps["0"]["marks"]["way"][s] == RF.way_word(ps["0"]["marks"]["C"][s]) for s in ps["0"]["marks"]["C"])
            hs = ps["0"]["H-share"]
            ok &= hs[0] == "read" and hs[1] == RF.h_share(ps["0"]["marks"]["way"], ps["0"]["marks"]["form"])
            ok &= {k: v["unread"] for k, v in V["rows"].items()} == {"C_s0": None, "M_s0": None, "C_s1": None, "M_s1": "끝나지 못함", "C_s2": "끝나지 못함",
                                                                       "M_s2": "끝나지 못함"}
            ok &= all(t.endswith("; 뺀 seed: seed 2 (끝나지 못함)") and " (두 seed)" in t for t in V["sentences"]["sizes_C"].values())
            ok &= V["V-card"]["passed"] is True and V["inputs_unchanged"] is True
            (runs / "mtrain_s0").mkdir()
            (runs / "mtrain_s0" / "status.json").write_text(json.dumps({"diverged": ["M_s0"]}))
            rep2 = py([CODE / "m4_report_f.py", "--out", TD / "rep2", "--eval", ev3, "--runs", runs], env)
            V2 = json.load(open(TD / "rep2" / "m4f_values.json")) if rep2.returncode == 0 else {}
            ok &= rep2.returncode == 0 and V2["rows"]["M_s0"]["unread"] == "학습 발산" and V2["per_seed"]["0"]["H-share"] == ["unread", "M 의 학습 발산"]
            ok &= all(m is None for m in V2["per_seed"]["0"]["marks"]["way"].values())
        check("3 report: seed 0 = passed report, seed copies, D_form 0, D_way words, H-share rule, two-seed sentences, V-card, divergence", bool(ok),
              rep.stderr[-500:] if rep.returncode else "")

        import m4_report_f as RF
        X, Y, U = RF.R.LESS, RF.R.SAME, RF.UNDEC
        rd = lambda v: ("read", v)   # noqa: E731
        S = RF.seeds_sentence
        cases = [(S({0: rd(X), 1: rd(X), 2: rd(X)}), f"{X} (세 seed)"),
                 (S({0: rd(X), 1: rd(X), 2: rd(U)}), f"{X} (세 seed 가운데 둘, seed 2 는 {U})"),
                 (S({0: rd(U), 1: rd(X), 2: rd(X)}), f"{X} (세 seed 가운데 둘, seed 0 은 {U})"),
                 (S({0: rd(X), 1: rd(U), 2: rd(U)}), f"{X} (seed 하나, 예비, 다른 두 seed 는 {U})"),
                 (S({0: rd(U), 1: rd(U), 2: rd(U)}), f"{U} (세 seed)"),
                 (S({0: rd(X), 1: rd(Y), 2: rd(X)}), f"{U} (seed 사이에 다름. seed 0 은 {X}, seed 1 은 {Y}, seed 2 는 {X})"),
                 (S({0: rd(X), 1: rd(X), 2: ("unread", "학습 발산")}), f"{X} (두 seed); 뺀 seed: seed 2 (학습 발산)"),
                 (S({0: rd(X), 1: rd(U), 2: ("unread", "g")}), f"{X} (seed 하나, 예비, seed 1 은 {U}); 뺀 seed: seed 2 (g)"),
                 (S({0: rd(X), 1: rd(Y), 2: ("unread", "g")}), f"{U} (seed 사이에 다름); 뺀 seed: seed 2 (g)"),
                 (S({0: rd(U), 1: rd(U), 2: ("unread", "g")}), f"{U} (두 seed); 뺀 seed: seed 2 (g)"),
                 (S({0: rd(Y), 1: ("unread", "a"), 2: ("unread", "b")}), f"{Y} (seed 하나, 예비); 뺀 seed: seed 1 (a), seed 2 (b)")]
        big = lambda a, b, c: dict(zip(RF.BIG, (a, b, c)))   # noqa: E731
        cases += [(RF.h_big(big(X, X, X)), "참"), (RF.h_big(big(X, Y, RF.R.MORE)), "거짓"), (RF.h_big(big(X, X, U)), "가르지 못함 (덜 당긴다 2 크기)"),
                  (RF.h_big(big(X, Y, U)), "가르지 못함 (덜 당긴다 1 크기)")]
        H2 = RF.h_big_two
        cases += [(H2(rd("참"), rd("참"), "참"), "참 (두 seed. seed 0 도 같은 쪽)"), (H2(rd("거짓"), rd("거짓"), "참"), "거짓 (두 seed)"),
                  (H2(rd("참"), rd("거짓"), "참"), f"{U} (seed 사이에 다름)"), (H2(rd("참"), rd(U), "참"), f"참 (seed 하나, 예비, seed 2 는 {U})"),
                  (H2(rd(U), rd("거짓"), "참"), f"거짓 (seed 하나, 예비, seed 1 은 {U})"), (H2(rd(U), rd(U), "참"), f"{U} (두 seed)"),
                  (H2(rd("참"), ("unread", "학습 발산"), "참"), "참 (seed 하나, 예비, seed 2 는 학습 발산)")]
        W, F_, WS = RF.W_LESS, RF.F_LESS, RF.SAME
        sh_ = lambda w, f: RF.h_share(big(*w), big(*f))   # noqa: E731
        cases += [(sh_((W, W, W), (WS, WS, U)), "학습 방식"), (sh_((W, W, W), (WS, WS, F_)), U),
                  (sh_((WS, WS, U), (F_, F_, F_)), "꼴"), (sh_((W, W, U), (F_, F_, U)), "둘 다"), (sh_((W, U, U), (F_, U, U)), U)]
        fb = lambda v, lo, hi: RF.form_mark({"value": v, "lo": lo, "hi": hi})   # noqa: E731
        cases += [(fb(0.12, 0.01, 0.3), RF.F_LESS), (fb(-0.12, -0.3, -0.01), RF.F_MORE), (fb(0.01, -0.08, 0.09), WS), (fb(0.01, -0.12, 0.09), U),
                  (fb(0.12, -0.01, 0.3), U)]
        cases += [(RF.paper_word("학습 방식 (세 seed)")[1], "학습 방식"), (RF.paper_word("꼴 (두 seed)")[1], "꼴"),
                  (RF.paper_word("둘 다 (세 seed 가운데 둘, seed 2 는 가르지 못함)")[1], "둘 다"),
                  (RF.paper_word("꼴 (seed 하나, 예비, 다른 두 seed 는 가르지 못함)")[1], None), (RF.paper_word(f"{U} (seed 사이에 다름)")[1], None), (RF.paper_word(f"{U} (세 seed)")[1], None)]
        bad = [(got, want) for got, want in cases if got != want]
        check("4 sentence rules of 4.1, 4.3, 4.2, 5.3, 5.2, 5.4", not bad, str(bad)[:600])

        trv = TD / "train_v"
        trv.mkdir()
        os.symlink(tr / "M_s1", trv / "M_s1")
        os.symlink(REF, trv / "PTC_s1")
        evv = TD / "ev_v"
        evv.mkdir()
        for f in ("dino_mid4.npz", "dino_mid4.json"):
            os.symlink(EVAL / f, evv / f)
        os.symlink(ev2 / "M_s1_e30.npz", evv / "M_s1_e30.npz")
        os.symlink(EVAL / "PTC_s0_e30.npz", evv / "PTC_s1_e30.npz")
        out = TD / "vid"
        rv = py([CODE / "m4_videos_f.py", "--out", out, "--train", trv, "--eval", evv, "--threads", "4", "--sets", json.dumps([["nine/ind", "InD", "1.0x", [0]]])],
                env)
        ok = rv.returncode == 0
        if ok:
            V = json.load(open(out / "videos.json"))
            ok &= V["seeds"]["B"] == 2 and V["seeds"]["M"] == 1 and V["seeds"]["C"] == 1 and V["panels"] == ["GT", "DINO-WM mid4 (B)", "M", "PT-C mid4 (C)"]
            files = [p for p in out.rglob("*") if p.suffix in (".mp4", ".png")]
            ok &= bool(files) and all(p.stem.endswith("_Bs2_MCs1") for p in files)
            strs = []

            def walk(x, key=None):
                if isinstance(x, dict):
                    for k, v in x.items():
                        if isinstance(k, str) and k.endswith((".mp4", ".png")):
                            strs.append(k)
                        walk(v, k)
                elif isinstance(x, list):
                    [walk(v, key) for v in x]
                elif isinstance(x, str) and x.endswith((".mp4", ".png")) and key != "episode":    # "episode": the dataset's own video name
                    strs.append(x)
            walk(V)
            where = lambda s: (Path(s) if os.path.isabs(s) else (out / s if "/" in s else out / "rollout" / s))   # noqa: E731  bare names: per version folder
            ok &= len(strs) >= 13 and all(where(s).exists() for s in strs) and all("_Bs2_MCs1" in s for s in strs)
            ok &= "M" in V["checks_summary"] and "PT-C mid4 (C)" in V["checks_summary"]
            sys.path.insert(0, str(CODE))
            import m4_videos_f as VF
            ok &= VF.mc_seed(1, TD / "nowhere", evv)[0] == 0 and VF.mc_seed(1, trv, evv)[0] == 1
        check("5 videos: panels, seeds, names _Bs2_MCs1, json paths exist, fallback to seed 0", bool(ok), rv.stderr[-600:] if rv.returncode else "")

        W_ = TD / "w"
        code = W_ / "results" / "cloth_mid4"
        code.mkdir(parents=True)
        for s in ("SHA256SUMS_m4_f", "SHA256SUMS_m4_m_v2", "SHA256SUMS_m4_m", "SHA256SUMS_m4_stage2", "SHA256SUMS_m4_stage1"):
            shutil.copy2(CODE / s, code / s)
            for line in (CODE / s).read_text().splitlines():
                f = line.split(None, 1)[1].strip()
                (code / f).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(CODE / f, code / f)
        for d in ("lc6_patch", "video_tools", "size_dynamics"):
            os.symlink(ROOT / "results" / d, W_ / "results" / d)
        (W_ / "thread0-clothsize" / "repro").mkdir(parents=True)
        (W_ / "thread0-clothsize" / "repro" / "env.sh").write_text("true\n")
        tw = W_ / "train_runs" / "cloth_mid4"
        for name in ("PTC_s1", "M_s0", "M_s1", "M_s2"):
            (tw / name).mkdir(parents=True)
            if name != "M_s2":
                (tw / name / "TRAIN_DONE").write_text("x")
        rw = W_ / "runs" / "cloth_mid4"
        (rw / "mtrain_s1").mkdir(parents=True)
        (rw / "mtrain_s1" / "status.json").write_text(json.dumps({"diverged": ["M_s1"]}))
        fake = TD / "bin" / "python"
        fake.parent.mkdir()
        fake.write_text(FAKE.replace("__REAL__", str(REAL_PY)))
        fake.chmod(0o755)
        log = TD / "fake.jsonl"
        base = {k: v for k, v in os.environ.items() if not k.startswith(("DINO_", "M4_", "FAKE_"))}
        base.update(DINO_WORK=str(W_), M4_PY=str(fake), FAKE_LOG=str(log), CUDA_VISIBLE_DEVICES="")
        sh = lambda *args, **kw: subprocess.run(["bash", str(code / "run_m4_f_eval.sh")] + list(args), capture_output=True, text=True,   # noqa: E731
                                                env=dict(base, **kw), timeout=600)
        r1 = sh("eval", "C1", FAKE_GPU="NVIDIA GeForce RTX 3090")
        ok = r1.returncode != 0 and not log.exists()
        (rw / "F_FAILED").unlink()
        r2 = sh("eval", "C1", "M0", "M1")
        calls = [json.loads(x) for x in log.read_text().splitlines()] if log.exists() else []
        ev_w = rw / "eval"
        want_c = [[str(code / "m4_eval.py"), "--run", str(tw / "PTC_s1"), "--step", st, "--out", str(ev_w / f"PTC_s1_e{j}.npz"), "--bs", "20", "--workers", "8"]
                  for st, j in (("53014", 26), ("55053", 27), ("57092", 28), ("59131", 29), ("61170", 30))]
        want_m = [[str(code / "m4_meval.py"), "--run", str(tw / "M_s0"), "--step", st, "--out", str(ev_w / f"M_s0_e{j}.npz"), "--bs", "20", "--workers", "8"]
                  for st, j in (("53014", 26), ("55053", 27), ("57092", 28), ("59131", 29), ("61170", 30))]
        ok &= r2.returncode == 0 and [c[1:] for c in calls] == want_c + want_m
        ok &= all((rw / f"EVAL_F_{x}_DONE").exists() for x in ("C1", "M0", "M1")) and "M1 diverged" in r2.stdout
        r3 = sh("eval", "M2")
        ok &= r3.returncode != 0 and "TRAIN_DONE" in (rw / "F_FAILED").read_text()
        (rw / "F_FAILED").unlink()
        r4, r5 = sh("report"), sh("videos")
        calls = [json.loads(x) for x in log.read_text().splitlines()]
        ok &= r4.returncode == 0 and r5.returncode == 0 and calls[-2][1:] == [str(code / "m4_report_f.py"), "--out", str(rw / "report_f")]
        ok &= calls[-1][1:] == [str(code / "m4_videos_f.py"), "--out", str(code / "videos_followup"), "--threads", "6"]
        check("6 run_m4_f_eval.sh: card rule, command lines and names, divergence skip, TRAIN_DONE needed, report and videos", bool(ok),
              r1.stdout[-150:] + r2.stdout[-300:] + r3.stdout[-150:] + r4.stdout[-150:])
    except Exception as e:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        check(f"raised {type(e).__name__}", False)
    finally:
        shutil.rmtree(TD, ignore_errors=True)
    print(f"{N[0] - len(FAILS)}/{N[0]} ok" + (f"; FAILED: {FAILS}" if FAILS else ""), flush=True)
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
