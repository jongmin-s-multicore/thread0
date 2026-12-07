"""LC6-patch Stage 0 report: V-read-D, V-ref, V-bridge-D and the stop rule (design 5.3, 5.4, 8; Engineer S4, S6, S7; Coder 2026-11-30). CPU, dino_wm env.

Steps 4..12: results/lehami_lcfs/lcfs_report.py is imported unchanged; on import it loads the copies of n3_stats.py (ROLL, ONE = 4..12, E1 over [:, 4:13]) and
lc_analyze.py (V-pos and P_EncProbe sums over 4..12) with their replacement counts checked (Engineer-passed in LC-fs). d is the Real sum over steps 4..12 (design 13, 5).
Parts of a DINO-WM all9-lr run-checkpoint (label DINO_s<seed>_e<epoch>), read in one of two ways (the size test's part keys, so lc_analyze's functions read them):
  shared   px/recon = lc6p_vread px_pair (episode n by D_(n mod 2) from its real tokens), px/<label> = the rollout drawn by D_(n mod 2), ahead1/<label> = the one step
           drawn by D_(n mod 2)
  own      px/recon = the checkpoint's own decoder on its real tokens, px/<label> and ahead1/<label> drawn by the own decoder
  both     px/real = counts.npz, z1/<label> and z1/copy (lc6p_dino_eval: the size test's E1 parts at k = 4..12 and 1..12)
V-read-D (lc6p_vread.json): every set, D_0, D_1 and the pair in [0.90, 1.10]; the nine in-range sets decide the stop rule.
V-ref: lc_analyze.in_range_gate (G1 P_EncDec = PE_roll, G2 e, G3 E1 over steps 4..12) of the ten run-checkpoints read by the shared pair: all ten pass G1-G3. If G1 or
  G2 fails anywhere, H-gate, H-form, H-out are 가를 수 없음; if G3 fails anywhere, H-token is too (design 5.3).
V-bridge-D: lc_analyze.small_side and large_side of the ten run-checkpoints read both ways: the arm values of 0.10x u_edge and 4.2x u_rel within 0.10 of each other and
  the classes equal; a failure does not stop (the sentence "두 decoder 의 읽기가 다르다" is added, comparisons only among shared-decoder rows).
Stop (design 8): an in-range set failing V-read-D or V-ref failing -> no arm training; the values go to Lab.
Outputs (never overwritten): <RUNS>/stage0/stage0.json, stage0.md. Nothing but the paths is printed.
usage: CUDA_VISIBLE_DEVICES= envs/dino_wm/bin/python -I results/lc6_patch/lc6p_stage0.py [--stage0 runs/lc6_patch/stage0]
"""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("LP_ROOT") or os.environ.get("DINO_WORK") or HERE.parents[1])
sys.path.insert(0, str(ROOT / "results" / "lehami_lcfs"))
import lcfs_report as R  # noqa: E402  (n3_stats and lc_analyze copies with steps 4..12)

LA, S = R.LA, R.S
L = LA.LC
BAND = (0.90, 1.10)
BRIDGE = 0.10


def parts_of(arr, vread, label, lab_key, way, counts):
    parts = {}
    for key in L.SETS:
        cond, size = key.split("/")
        p = parts.setdefault(cond, {})
        p[f"{size}/px/real"] = np.asarray(arr[f"px/real/{key}"], np.float64)
        p[f"{size}/names"] = counts[f"names/{key}"][: len(p[f"{size}/px/real"])]
        if way == "shared":
            p[f"{size}/px/recon"] = np.asarray(vread[f"px_pair/{key}"], np.float64)
            p[f"{size}/px/{label}"] = np.asarray(arr[f"px/roll_shared/{lab_key}/{key}"], np.float64)
            p[f"{size}/ahead1/{label}"] = np.asarray(arr[f"px/one_shared/{lab_key}/{key}"], np.float64)
        else:
            p[f"{size}/px/recon"] = np.asarray(arr[f"px/recon_own/{lab_key}/{key}"], np.float64)
            p[f"{size}/px/{label}"] = np.asarray(arr[f"px/roll_own/{lab_key}/{key}"], np.float64)
            p[f"{size}/ahead1/{label}"] = np.asarray(arr[f"px/one_own/{lab_key}/{key}"], np.float64)
        for q in (f"{size}/px/{label}",):
            p[q] = p[q].copy()
            p[q][:, :4] = p[f"{size}/px/recon"][:, :4]               # steps 0-3 are the given frames (not read: steps 4..12)
        p[f"{size}/z1/{label}"] = np.asarray(arr[f"z1/{lab_key}/{key}"], np.float64)
        p[f"{size}/z1/copy"] = np.asarray(arr[f"z1/copy/{key}"], np.float64)
    return parts


def rows(arr, vread, meta, counts, way):
    per = {}
    for lab in meta["models"]:
        m = re.match(r"all9lr_s(\d+)_e(\d+)$", lab)
        sd, k = int(m.group(1)), int(m.group(2))
        label = LA.label_of("DINO", sd, k)
        per[(sd, k)] = (parts_of(arr, vread, label, lab, way, counts), label)
    gates = {l: LA.in_range_gate(parts, l) for parts, l in per.values()}
    return per, gates, LA.small_side(per), LA.large_side(per)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage0", default=str(ROOT / "runs" / "lc6_patch" / "stage0"))
    ap.add_argument("--counts", default=str(ROOT / "runs" / "lehami_cloth" / "prep" / "counts.npz"))
    a = ap.parse_args(argv)
    st = Path(a.stage0)
    for f in ("stage0.json", "stage0.md"):
        if (st / f).exists():
            raise SystemExit(f"{st / f} exists: never overwritten")
    t0 = time.time()
    counts = dict(np.load(a.counts, allow_pickle=False))
    arr = dict(np.load(st / "dino_c4.npz", allow_pickle=False))
    vread = dict(np.load(st / "vread.npz", allow_pickle=False))
    meta = json.load(open(st / "dino_c4.json"))
    vr = json.load(open(st / "vread.json"))
    out = {"V-read-D": {"in_range_all_pass": vr["in_range_all_pass"], "in_range_failing": vr["in_range_failing"],
                        "sets": {k: v["P_EncDec"] for k, v in vr["sets"].items()}, "in_band": {k: v["in_band"] for k, v in vr["sets"].items()}}}
    blocks = {}
    for way in ("shared", "own"):
        per, gates, small, large = rows(arr, vread, meta, counts, way)
        blocks[way] = {"gate": gates, "small": small, "large": large}
    g = blocks["shared"]["gate"]
    n = len(g)
    g1, g2, g3 = (all(v[x] for v in g.values()) for x in ("G1", "G2", "G3"))
    out["V-ref"] = {"run_checkpoints": n, "G1_all": g1, "G2_all": g2, "G3_all": g3, "passed": bool(n == 10 and g1 and g2 and g3),
                    "counts": {x: sum(bool(v[x]) for v in g.values()) for x in ("G1", "G2", "G3")},
                    "consequence": None if (g1 and g2 and g3) else ("H-gate, H-form, H-out: 가를 수 없음" if not (g1 and g2) else "") + ("; H-token: 가를 수 없음" if not g3 else "")}
    sh, ow = blocks["shared"], blocks["own"]
    vb = {"u_edge_a010": {"shared": sh["small"]["a010"]["u_edge"]["arm"]["value"], "own": ow["small"]["a010"]["u_edge"]["arm"]["value"],
                          "class_shared": sh["small"]["a010"]["class_u_edge"], "class_own": ow["small"]["a010"]["class_u_edge"]},
          "u_rel_a420": {"shared": sh["large"]["a420"]["u_rel"]["arm"]["value"], "own": ow["large"]["a420"]["u_rel"]["arm"]["value"],
                         "class_shared": sh["large"]["a420"]["class_u_rel"], "class_own": ow["large"]["a420"]["class_u_rel"]}}
    for v in vb.values():
        v["passed"] = bool(v["shared"] is not None and v["own"] is not None and abs(v["shared"] - v["own"]) <= BRIDGE and v["class_shared"] == v["class_own"])
    vb["passed"] = all(v["passed"] for k, v in vb.items() if k != "passed")
    vb["sentence_if_failed"] = None if vb["passed"] else "두 decoder 의 읽기가 다르다 (견줌은 함께 쓰는 decoder 의 행끼리만)"
    out["V-bridge-D"] = vb
    stop = (not out["V-read-D"]["in_range_all_pass"]) or (not out["V-ref"]["passed"])
    out["stop"] = {"stop": bool(stop), "rule": "design 8: an in-range V-read-D failure or a V-ref failure -> no arm training, values to Lab"}
    out["checks"] = {"checkpoints_equal_lc": all(v["equal_lc"] for v in meta["checkpoints"].values()), "zreal_vs_lc": meta["checks"]["zreal_vs_lc"],
                     "encode_obs_vs_evaltok_max": max(meta["checks"]["encode_obs_vs_evaltok"].values())}
    out["blocks"] = blocks
    out["meta"] = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "design": "results/lab/design/20261130_lc6_patch/design.md (35f4c63fdf82998b)",
                   "steps": S.ROLL, "inputs_sha256": {f: R.sha256(st / f) for f in ("dino_c4.npz", "dino_c4.json", "vread.npz", "vread.json")},
                   "script_sha256": R.sha256(os.path.abspath(__file__)), "lcfs_report_sha256": R.sha256(R.__file__), "seconds": round(time.time() - t0, 1)}
    LA.A.write_new(str(st / "stage0.json"), json.dumps(LA.A.clean(out), indent=1, ensure_ascii=False))
    LA.A.write_new(str(st / "stage0.md"), table(LA.A.clean(out)))
    print(f"wrote {st / 'stage0.json'}", flush=True)
    return 0


def table(o):
    f3 = lambda x: "-" if x is None else f"{x:.3f}"
    L_ = ["# LC6-patch Stage 0 (values)", "", f"Made {o['meta']['utc']}. Steps 4-12.", "", "## V-read-D (P_EncDec)", "", "| set | D0 | D1 | pair | in band |", "|---|---|---|---|---|"]
    for k, v in o["V-read-D"]["sets"].items():
        L_.append(f"| {k} | {f3(v['D0'])} | {f3(v['D1'])} | {f3(v['pair'])} | {all(o['V-read-D']['in_band'][k].values())} |")
    r = o["V-ref"]
    L_ += ["", f"## V-ref: {'passed' if r['passed'] else 'not passed'} (G1 {r['counts']['G1']}/10, G2 {r['counts']['G2']}/10, G3 {r['counts']['G3']}/10)", ""]
    vb = o["V-bridge-D"]
    L_ += [f"## V-bridge-D: {'passed' if vb['passed'] else 'not passed'}", "",
           f"- 0.10x u_edge: shared {f3(vb['u_edge_a010']['shared'])} ({vb['u_edge_a010']['class_shared']}), own {f3(vb['u_edge_a010']['own'])} ({vb['u_edge_a010']['class_own']})",
           f"- 4.2x u_rel: shared {f3(vb['u_rel_a420']['shared'])} ({vb['u_rel_a420']['class_shared']}), own {f3(vb['u_rel_a420']['own'])} ({vb['u_rel_a420']['class_own']})", "",
           f"## Stop: {o['stop']['stop']}", "", "## Checks", "", "- " + json.dumps(o["checks"], ensure_ascii=False)]
    return "\n".join(L_) + "\n"


if __name__ == "__main__":
    sys.exit(main())
