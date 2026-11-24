"""Test of the rung resolution of law_plan.py with hand-made files in exactly the two formats of the rung selection (CC4; Coder 2026-11-19). No real file of the test is read: every file is made here in a scratch folder.
  rungs.json  written by select_rungs.py (its main, on a fake stage0.json that this script writes: candidates with candidate_passes and n3_usable)
  s1.json     written by hand in the format of s1_check.py: "rungs_after_s1" {"small"|"large": {"rungs", "dropped_by_s1", "n3_usable_after_s1": {rung: bool}}}
Cases: one rung without n3; s1.json that drops a rung and removes the n3 of a rung (s1.json wins over rungs.json); only rungs.json (no s1.json); LAW_RUNGS alone (every rung has n3), with LAW_N3_RUNGS (a subset), with none;
the errors (n3 that is not a subset, LAW_N3_RUNGS without LAW_RUNGS, a file in another format, a rung code that is not aNNN, both sides empty: no fallback to rungs.json when s1.json exists, no input at all) with exit code 2 of the command line.
usage: python test_law_plan.py [--work <scratch folder>]       exit code 0 when every case is as expected
"""
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import law_plan as LP  # noqa: E402
import select_rungs as SR  # noqa: E402

WORK = sys.argv[sys.argv.index("--work") + 1] if "--work" in sys.argv else os.environ["DINO_WORK"] + "/runs/lab/size_law/check/law_plan_test"
shutil.rmtree(WORK, ignore_errors=True)
os.makedirs(WORK)
BAD = []


def check(name, ok, detail=""):
    print(f"[{'ok ' if ok else 'BAD'}] {name}" + ("" if ok else f": {detail}"))
    if not ok:
        BAD.append(name)


def stage0(passing, n3):
    return {"rule": "fake stage0 of the test", "candidates": {n: {"candidate_passes": n in passing, "n3_usable": n in n3} for n in SR.SIDES["small"]["all"] + SR.SIDES["large"]["all"]}}


def make_rungs_json(name, passing, n3):
    f0, f1 = f"{WORK}/{name}_stage0.json", f"{WORK}/{name}_rungs.json"
    json.dump(stage0(passing, n3), open(f0, "w"))
    assert SR.main([f0, f1]) == 0  # select_rungs.py's own main writes the file
    return f1


def make_s1_json(name, small, large):
    f = f"{WORK}/{name}_s1.json"
    json.dump({"made_by": "s1_check.py (hand-made in the test)", "rungs_after_s1": {"small": small, "large": large}, "pass_flags": {"counts": True}}, open(f, "w"), indent=1)
    return f


def env(**kw):
    e = {k: v for k, v in os.environ.items() if not k.startswith("LAW_")}
    e["LAW_S1_FILE"] = f"{WORK}/none_s1.json"
    e["LAW_RUNGS_FILE"] = f"{WORK}/none_rungs.json"  # no real file is ever read
    e.update({k: v for k, v in kw.items() if v is not None})
    return e


def cli(args, **kw):
    p = subprocess.run([sys.executable, "-B", f"{HERE}/law_plan.py"] + args, env=env(**kw), capture_output=True, text=True)
    return p.returncode, p.stdout.strip(), p.stderr.strip()


def with_env(fn, **kw):
    old = dict(os.environ)
    os.environ.update({k: v for k, v in env(**kw).items()})
    for k in [k for k in os.environ if k.startswith("LAW_") and k not in env(**kw)]:
        del os.environ[k]
    try:
        return fn()
    finally:
        os.environ.clear()
        os.environ.update(old)


def part_sizes(arm, cond, **kw):
    def run():
        R = LP.resolve()
        return [p["sizes"] for p in LP.parts(arm, R["rungs"], R["n3"]) if p["cond"] == cond]
    return with_env(run, **kw)


ALL6 = {"a020", "a015", "a010", "a300", "a350", "a500"}
# A: rungs.json of select_rungs.py: six rungs, n3 for a020, a010, a300 (a015, a350 and a500 have none)
RA = make_rungs_json("A", ALL6 | {"a012", "a420"}, {"a020", "a010", "a300"})
d = json.load(open(RA))
check("A: select_rungs.py wrote the format (made_by, input, rule, small, large with rungs and n3_usable)", d["made_by"] == "select_rungs.py" and d["small"]["rungs"] == ["a020", "a015", "a010"] and d["large"]["rungs"] == ["a300", "a350", "a500"]
      and d["small"]["n3_usable"] == {"a020": True, "a015": False, "a010": True} and d["large"]["n3_usable"] == {"a300": True, "a350": False, "a500": False})
R = with_env(LP.resolve, LAW_RUNGS_FILE=RA)
check("A: only rungs.json: the six rungs, small then large; n3 for a020, a010, a300", R["rungs"] == ["a020", "a015", "a010", "a300", "a350", "a500"] and R["n3"] == ["a020", "a010", "a300"] and "rungs.json" in R["source"], str(R))
check("A: all9 ladder n3 has the sizes a020, a010, a300 only (the rungs a015, a350, a500 have the n1 conditions only)", part_sizes("all9", "ln3", LAW_RUNGS_FILE=RA)[0] == ["a020", "a010", "a300"] and len(part_sizes("all9", "ln3", LAW_RUNGS_FILE=RA)) == 2)
check("A: ladder n1, ladder n1 from step 4 have all six rungs; the baselines have the three in-range sizes (n1, n1 step 4, n3)", part_sizes("all9", "ln1", LAW_RUNGS_FILE=RA)[0] == ["a020", "a015", "a010", "a300", "a350", "a500"]
      and part_sizes("all9", "ln1s4", LAW_RUNGS_FILE=RA)[0] == ["a020", "a015", "a010", "a300", "a350", "a500"] and all(part_sizes("all9", c, LAW_RUNGS_FILE=RA)[0] == ["a026", "ind", "a248"] for c in ("bn1", "bn1s4", "bn3")))
check("A: mid4L, ind and ends2 ladder n1 have all six rungs (no n3 condition for them)", all(part_sizes(arm, "ln1", LAW_RUNGS_FILE=RA)[0] == ["a020", "a015", "a010", "a300", "a350", "a500"] for arm in ("mid4L", "ind", "ends2")))
code, out, err = cli(["resolve"], LAW_RUNGS_FILE=RA)
check("A: the command line resolve prints RUNGS|N3|SOURCE", code == 0 and out.split("|")[0] == "a020,a015,a010,a300,a350,a500" and out.split("|")[1] == "a020,a010,a300", out)

# B: s1.json drops a010 and a500, removes the n3 of a020 (n3 after S1: a015 yes, a300 yes, a350 no); it wins over rungs.json
SB = make_s1_json("B", {"rungs": ["a020", "a015"], "dropped_by_s1": ["a010"], "n3_usable_after_s1": {"a020": False, "a015": True}}, {"rungs": ["a300", "a350"], "dropped_by_s1": ["a500"], "n3_usable_after_s1": {"a300": True, "a350": False}})
R = with_env(LP.resolve, LAW_RUNGS_FILE=RA, LAW_S1_FILE=SB)
check("B: s1.json present: its final list is used (a010 and a500 are gone), n3 after S1 is a015, a300; rungs.json is not used", R["rungs"] == ["a020", "a015", "a300", "a350"] and R["n3"] == ["a015", "a300"] and "s1.json" in R["source"] and "dropped by S1: a010,a500" in R["source"], str(R))
check("B: ladder n3 has a015, a300 only; ladder n1 and n1 from step 4 have the four rungs; a010 and a500 are in no part", part_sizes("all9", "ln3", LAW_RUNGS_FILE=RA, LAW_S1_FILE=SB)[0] == ["a015", "a300"] and part_sizes("all9", "ln1", LAW_RUNGS_FILE=RA, LAW_S1_FILE=SB)[0] == ["a020", "a015", "a300", "a350"]
      and part_sizes("all9", "ln1s4", LAW_RUNGS_FILE=RA, LAW_S1_FILE=SB)[0] == ["a020", "a015", "a300", "a350"] and not any("a010" in s or "a500" in s for c in ("ln1", "ln3", "ln1s4") for s in part_sizes("all9", c, LAW_RUNGS_FILE=RA, LAW_S1_FILE=SB)))
code, out, err = cli(["resolve"], LAW_RUNGS_FILE=RA, LAW_S1_FILE=SB)
check("B: the command line resolve prints the s1 list", code == 0 and out.split("|")[0] == "a020,a015,a300,a350" and out.split("|")[1] == "a015,a300" and "s1.json" in out.split("|")[2], out)
# the chain's way: it exports the result; a later call sees the same lists whatever the files say
R2 = with_env(LP.resolve, LAW_RUNGS="a020,a015,a300,a350", LAW_N3_RUNGS="a015,a300", LAW_RUNGS_SOURCE=R["source"], LAW_S1_FILE=SB)
check("B: exported LAW_RUNGS, LAW_N3_RUNGS and LAW_RUNGS_SOURCE give the same lists and keep the source text", R2["rungs"] == R["rungs"] and R2["n3"] == R["n3"] and R2["source"] == R["source"])

# C: the overrides
R = with_env(LP.resolve, LAW_RUNGS="a020,a350")
check("C: LAW_RUNGS alone: every rung has n3", R["rungs"] == ["a020", "a350"] and R["n3"] == ["a020", "a350"], str(R))
R = with_env(LP.resolve, LAW_RUNGS="a020,a015,a350", LAW_N3_RUNGS="a020")
check("C: LAW_RUNGS with LAW_N3_RUNGS: the subset has n3", R["n3"] == ["a020"] and part_sizes("all9", "ln3", LAW_RUNGS="a020,a015,a350", LAW_N3_RUNGS="a020")[0] == ["a020"])
R = with_env(LP.resolve, LAW_RUNGS="a020,a350", LAW_N3_RUNGS="none")
n_all9 = lambda **kw: with_env(lambda: len(LP.parts("all9", LP.resolve()["rungs"], LP.resolve()["n3"])), **kw)
check("C: LAW_N3_RUNGS=none: no rung has n3, all9 has no ladder n3 part (10 parts instead of 12), the baselines keep n3", R["n3"] == [] and n_all9(LAW_RUNGS="a020,a350", LAW_N3_RUNGS="none") == 10 and n_all9(LAW_RUNGS="a020,a350") == 12
      and part_sizes("all9", "bn3", LAW_RUNGS="a020,a350", LAW_N3_RUNGS="none")[0] == ["a026", "ind", "a248"])
check("C: LAW_RUNGS wins over the files", with_env(LP.resolve, LAW_RUNGS="a020", LAW_RUNGS_FILE=RA, LAW_S1_FILE=SB)["rungs"] == ["a020"])
code, out, err = cli(["resolve"], LAW_RUNGS="a020,a350", LAW_N3_RUNGS="none")
check("C: the command line prints none when no rung has n3", code == 0 and out == "a020,a350|none|LAW_RUNGS and LAW_N3_RUNGS", out)

# D: the errors (exit code 2)
for name, kw, phrase in (("n3 that is not a subset of the rungs", {"LAW_RUNGS": "a020", "LAW_N3_RUNGS": "a350"}, "not a subset"),
                         ("LAW_N3_RUNGS without LAW_RUNGS", {"LAW_N3_RUNGS": "a020"}, "without LAW_RUNGS"),
                         ("a rung code that is not aNNN", {"LAW_RUNGS": "0.10,a350"}, "size code"),
                         ("a rung twice", {"LAW_RUNGS": "a020,a020"}, "twice"),
                         ("no input at all (no LAW_RUNGS, no s1.json, no rungs.json)", {}, "no rungs")):
    code, out, err = cli(["resolve"], **kw)
    check(f"D: {name}: exit code 2 and a message", code == 2 and phrase in err, f"{code} {err}")
bad_list = f"{WORK}/bad_list.json"
json.dump(["a020", "a015"], open(bad_list, "w"))
code, out, err = cli(["resolve"], LAW_RUNGS_FILE=bad_list)
check("D: a rungs file that is a plain list (not the format of select_rungs.py): exit code 2", code == 2 and "format of select_rungs.py" in err, f"{code} {err}")
bad_s1 = f"{WORK}/bad_s1.json"
json.dump({"rungs_after_s1": {"small": {"rungs": ["a020"]}}}, open(bad_s1, "w"))
code, out, err = cli(["resolve"], LAW_S1_FILE=bad_s1, LAW_RUNGS_FILE=RA)
check("D: an s1.json without large and n3_usable_after_s1: exit code 2, no fallback to rungs.json", code == 2 and "format of s1_check.py" in err, f"{code} {err}")

# E: both sides empty
SE = make_s1_json("E", {"rungs": [], "dropped_by_s1": ["a020", "a015"], "n3_usable_after_s1": {}}, {"rungs": [], "dropped_by_s1": ["a300"], "n3_usable_after_s1": {}})
code, out, err = cli(["resolve"], LAW_S1_FILE=SE, LAW_RUNGS_FILE=RA)
check("E: s1.json with no rung on either side: exit code 2, no fallback to rungs.json (the rungs that S1 dropped are not brought back)", code == 2 and "no rung is left" in err, f"{code} {err}")
RE = make_rungs_json("E", set(), set())
code, out, err = cli(["resolve"], LAW_RUNGS_FILE=RE)
check("E: rungs.json with both_sides_empty: exit code 2", code == 2 and "no rung is left" in err, f"{code} {err}")

# F: a side with one rung only, n3 on both
RF = make_rungs_json("F", {"a012", "a350", "a300"}, {"a012", "a300", "a350"})
R = with_env(LP.resolve, LAW_RUNGS_FILE=RF)
check("F: select_rungs.py's fallback rung (a012) and a side with its own order: small a012; large a300, a350; n3 for all three", R["rungs"] == ["a012", "a300", "a350"] and R["n3"] == ["a012", "a300", "a350"], str(R))

print(f"{len([1 for _ in BAD])} failed" if BAD else "all cases as expected")
sys.exit(1 if BAD else 0)
