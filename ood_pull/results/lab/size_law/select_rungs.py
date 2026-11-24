#!/usr/bin/env python3
"""The rung choice of the size conservation law test (design results/lab/design/20261119_size_conservation_law/design.md 9.1, "rung 을 고르는 규칙"; Engineer's criteria "Stage 0 이 model 의 예측을 보지 않음" (c)).
The only input is stage0.json (stage0_check.py): select_rungs(stage0: dict) reads nothing else (no file, no model output). The rule, fixed before any result:
  small side: a020 (0.20), a015 (0.15) and the far rung: a010 (0.10) when a010 passed Stage 0, else a012 (0.12).
  large side: a300 (3.0),  a350 (3.5)  and the far rung: a500 (5.0)  when a500 passed Stage 0, else a420 (4.2).
  A chosen rung that did not pass is not there (the far rung is not replaced by another one: a012 is looked at only when a010 failed). "Passed" = candidate_passes of the candidate in stage0.json.
  A side with fewer than two rungs is not used for H-range. A side with no rung is not used for H-law; H-law is then judged on the other side only. Both sides empty: both_sides_empty is true in the output (design 10: Lab is told and the design is looked at again; the job run_law_s0.sh writes the marker S0_NO_RUNG).
  n3_usable of a rung: the stage0.json flag n3_usable (the rung passed and its n3 passed S0b and, under the rule per_k, S0c-S0f); a rung without n3 is used with n1 only.
usage: python select_rungs.py <stage0.json> <out.json>      (writes the choice and the sha256 of its input)
       python select_rungs.py --selftest                   (hand inputs: each of the rules above, both ends of every case; rc 0 when all hold)
"""
import hashlib
import json
import sys

SIDES = {
    "small": {"near": ["a020", "a015"], "far": "a010", "far_fallback": "a012", "all": ["a020", "a015", "a012", "a010"]},
    "large": {"near": ["a300", "a350"], "far": "a500", "far_fallback": "a420", "all": ["a300", "a350", "a420", "a500"]},
}


def _passes(stage0, name):
    c = stage0.get("candidates", {}).get(name)
    return bool(c is not None and c.get("candidate_passes") is True)


def _n3(stage0, name):
    c = stage0.get("candidates", {}).get(name)
    return bool(c is not None and c.get("n3_usable") is True)


def select_rungs(stage0):
    """stage0: the content of stage0.json -> {"small": {...}, "large": {...}, "h_law_sides": [...], "both_sides_empty": bool}. Reads nothing but the dict."""
    out = {}
    for side, r in SIDES.items():
        far = r["far"] if _passes(stage0, r["far"]) else r["far_fallback"]
        considered = r["near"] + [far]
        rungs = [x for x in considered if _passes(stage0, x)]
        out[side] = {"considered": considered, "far_rung": far, "far_is_fallback": far == r["far_fallback"], "rungs": rungs, "not_passed": [x for x in considered if x not in rungs],
                     "n3_usable": {x: _n3(stage0, x) for x in rungs}, "n_rungs": len(rungs), "use_for_h_range": len(rungs) >= 2, "use_for_h_law": len(rungs) >= 1,
                     "candidates_that_passed_but_are_not_chosen": [x for x in r["all"] if _passes(stage0, x) and x not in rungs]}
    out["h_law_sides"] = [s for s in ("small", "large") if out[s]["use_for_h_law"]]
    out["h_range_sides"] = [s for s in ("small", "large") if out[s]["use_for_h_range"]]
    out["both_sides_empty"] = not out["h_law_sides"]
    return out


def _fake(passing, n3=()):
    return {"candidates": {n: {"candidate_passes": n in passing, "n3_usable": n in n3} for n in SIDES["small"]["all"] + SIDES["large"]["all"]}}


def selftest():
    ALL = set(SIDES["small"]["all"] + SIDES["large"]["all"])
    res = []

    def check(name, ok, detail=""):
        res.append((name, bool(ok), detail))
        print(f"[{'ok ' if ok else 'BAD'}] {name}" + (f": {detail}" if not ok and detail else ""))

    s = select_rungs(_fake(ALL))
    check("all pass: small a020, a015, a010 and large a300, a350, a500 (a012 and a420 are not used)", s["small"]["rungs"] == ["a020", "a015", "a010"] and s["large"]["rungs"] == ["a300", "a350", "a500"]
          and s["small"]["candidates_that_passed_but_are_not_chosen"] == ["a012"] and s["large"]["candidates_that_passed_but_are_not_chosen"] == ["a420"], str(s))
    check("all pass: both sides are used for H-law and for H-range", s["h_law_sides"] == ["small", "large"] and s["h_range_sides"] == ["small", "large"] and not s["both_sides_empty"])
    s = select_rungs(_fake(ALL - {"a010"}))
    check("a010 fails: the far rung is a012 (fallback)", s["small"]["rungs"] == ["a020", "a015", "a012"] and s["small"]["far_rung"] == "a012" and s["small"]["far_is_fallback"] is True)
    s = select_rungs(_fake(ALL - {"a010", "a012"}))
    check("a010 and a012 fail: small is a020, a015 (no far rung)", s["small"]["rungs"] == ["a020", "a015"] and s["small"]["not_passed"] == ["a012"] and s["small"]["use_for_h_range"] is True)
    s = select_rungs(_fake(ALL - {"a500"}))
    check("a500 fails: the far rung is a420", s["large"]["rungs"] == ["a300", "a350", "a420"] and s["large"]["far_is_fallback"] is True)
    s = select_rungs(_fake(ALL - {"a500", "a420"}))
    check("a500 and a420 fail: large is a300, a350", s["large"]["rungs"] == ["a300", "a350"] and s["large"]["not_passed"] == ["a420"])
    s = select_rungs(_fake({"a010"} | set(SIDES["large"]["all"])))
    check("small has one rung (only a010 passes): not used for H-range, still used for H-law", s["small"]["rungs"] == ["a010"] and s["small"]["use_for_h_range"] is False and s["small"]["use_for_h_law"] is True
          and s["h_range_sides"] == ["large"] and s["h_law_sides"] == ["small", "large"])
    s = select_rungs(_fake({"a012", "a015"} | set(SIDES["large"]["all"])))
    check("a010 fails, a012 and a015 pass, a020 fails: a015 and a012 (two rungs)", s["small"]["rungs"] == ["a015", "a012"] and s["small"]["use_for_h_range"] is True)
    s = select_rungs(_fake(set(SIDES["large"]["all"])))
    check("small has no rung: H-law is judged on large only, small is not used for H-range", s["small"]["rungs"] == [] and s["h_law_sides"] == ["large"] and s["h_range_sides"] == ["large"] and not s["both_sides_empty"])
    s = select_rungs(_fake(set()))
    check("no rung on either side: both_sides_empty", s["both_sides_empty"] is True and s["h_law_sides"] == [] and s["h_range_sides"] == [])
    s = select_rungs(_fake({"a012", "a015"}))
    check("a010 fails and a012 passes, a020 fails: far rung a012, a015: two rungs", s["small"]["rungs"] == ["a015", "a012"])
    s = select_rungs(_fake({"a012"}))
    check("only a012 passes (a010 fails): one rung, the fallback", s["small"]["rungs"] == ["a012"] and s["small"]["use_for_h_range"] is False)
    s = select_rungs(_fake({"a010", "a012"}))
    check("a010 and a012 pass: only a010 is used, a012 is listed as not chosen", s["small"]["rungs"] == ["a010"] and s["small"]["candidates_that_passed_but_are_not_chosen"] == ["a012"])
    s = select_rungs(_fake(ALL, n3={"a020", "a010", "a300"}))
    check("n3_usable follows the flag of stage0.json per rung", s["small"]["n3_usable"] == {"a020": True, "a015": False, "a010": True} and s["large"]["n3_usable"] == {"a300": True, "a350": False, "a500": False})
    s = select_rungs({"candidates": {"a020": {"candidate_passes": "yes"}, "a015": {}}})
    check("a candidate_passes that is not the boolean true does not count", s["small"]["rungs"] == [] and s["both_sides_empty"] is True)
    # the function reads nothing but its argument: no open(), no model output
    import builtins
    real_open = builtins.open
    calls = []

    def no_open(*a, **k):
        calls.append(a)
        raise AssertionError("open called")

    builtins.open = no_open
    try:
        select_rungs(_fake(ALL))
    finally:
        builtins.open = real_open
    check("select_rungs opens no file", not calls)
    src = open(__file__).read()
    body = src[src.index("def select_rungs"):src.index("def _fake")]
    check("the source of select_rungs has no open, json.load, import, torch or numpy", not any(w in body for w in ("open(", "json.load", "import ", "torch", "numpy", "np.")))
    bad = [n for n, o, d in res if not o]
    print(f"{len(res)} cases, {len(bad)} failed")
    return 0 if not bad else 1


def main(argv):
    if argv and argv[0] == "--selftest":
        return selftest()
    if len(argv) != 2:
        print(__doc__)
        return 2
    path, out = argv
    raw = open(path, "rb").read()
    stage0 = json.loads(raw)
    sel = select_rungs(stage0)
    doc = {"made_by": "select_rungs.py", "input": {"file": path, "sha256": hashlib.sha256(raw).hexdigest(), "stage0_rule": stage0.get("rule")}, "rule": __doc__.split("\n")[2:9], **sel}
    json.dump(doc, open(out, "w"), indent=1)
    print(json.dumps({s: sel[s]["rungs"] for s in ("small", "large")}), "h_law_sides", sel["h_law_sides"], "h_range_sides", sel["h_range_sides"], "both_sides_empty", sel["both_sides_empty"])
    if sel["both_sides_empty"]:
        print("BOTH SIDES EMPTY: no candidate passed Stage 0 on either side (design 10: stop, tell Lab)")
    return 0  # the choice is a result, not an error of the program


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
