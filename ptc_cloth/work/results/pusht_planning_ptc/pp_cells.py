"""The cells stage of the PushT planning runs whose rows ran on several hosts (Lab 2026-12-08; Coder). run_pp_eval_v3.sh (passed, SHA256SUMS_pp_eval_v3
6ca6c093, not changed) writes CELL_<X>_DONE only when every row of the cell is in the RUNS/plan of the host that finished the last row; with the rows split over
hosts no host had all of them, so no marker was written, and the report stage stops without CELL_A_DONE. This script looks at the gathered RUNS folder and
writes the markers.

For each cell (A: deq, ptc, deq1; B: deq, ptc; C: deq, ptc) it checks that every row folder RUNS/plan/<cell>_<row> holds plan.json, plan.npz and host.json
(non-empty files), and that host.json's "gpu" contains the card kind (--card, default "RTX 3060"; the same test as pp_vhost.py cards). When all holds it
writes RUNS/CELL_<X>_DONE (UTC time, as run_pp_eval_v3.sh does); when anything is missing it writes no marker and prints why.
The rules of run_pp_eval_v3.sh are kept:
  - RUNS/stage1 must hold STAGE1_DONE or PTC_DIVERGED. With PTC_DIVERGED the ptc rows are not needed and cells B and C are not run (design 7), so only
    CELL_A_DONE (deq, deq1) can be written.
  - RUNS/C_SKIPPED (no row of cell B with 3 successes, design 7): cell C is not run; no CELL_C_DONE, and this is not a fault.
  - A marker that exists is not rewritten; its cell is still checked, and a failed check is printed (the marker is kept, tell Lab).
No result value is read: plan.json and plan.npz are only tested for existence and size; only host.json is opened. RUNS/cells.json records the check
(rows, host and card of each row, problems); --dry checks and prints only.
Exit 0: every cell is done, or not run by the rules above. 1: a cell has a missing row or file or another card. 2: RUNS or its stage1 marker is missing.
usage: python3 -I results/pusht_planning_ptc/pp_cells.py RUNS [--card "RTX 3060"] [--dry]
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

ROWS = {"A": ("deq", "ptc", "deq1"), "B": ("deq", "ptc"), "C": ("deq", "ptc")}
FILES = ("plan.json", "plan.npz", "host.json")


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def check_row(plan, cell, row, card):
    d = plan / f"{cell}_{row}"
    rec, bad = {"folder": d.name}, []
    if not d.is_dir():
        return rec, [f"{d.name}: no row folder"]
    for f in FILES:
        p = d / f
        if not p.is_file():
            bad.append(f"{d.name}: no {f}")
        elif p.stat().st_size == 0:
            bad.append(f"{d.name}: {f} is empty")
    if (d / "host.json").is_file() and (d / "host.json").stat().st_size:
        try:
            j = json.loads((d / "host.json").read_text())
        except (OSError, ValueError) as e:
            return rec, bad + [f"{d.name}: host.json does not load ({type(e).__name__})"]
        gpu = j.get("gpu") if isinstance(j, dict) else None
        rec.update(host=j.get("host") if isinstance(j, dict) else None, gpu=gpu)
        if not isinstance(gpu, str) or card not in gpu:
            bad.append(f"{d.name}: card {gpu!r} is not {card}")
    return rec, bad


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("runs")
    ap.add_argument("--card", default="RTX 3060")
    ap.add_argument("--dry", action="store_true", help="check and print; write nothing")
    a = ap.parse_args(argv)
    R = Path(a.runs)
    if not R.is_dir():
        print(f"cells: no RUNS folder {R}", file=sys.stderr)
        return 2
    s1 = R / "stage1"
    if not ((s1 / "STAGE1_DONE").exists() or (s1 / "PTC_DIVERGED").exists()):
        print(f"cells: no STAGE1_DONE / PTC_DIVERGED in {s1}", file=sys.stderr)
        return 2
    div = (s1 / "PTC_DIVERGED").exists()
    out, fault = {"runs": str(R), "card": a.card, "ptc_diverged": div, "checked": utc(), "cells": {}}, False
    for cell, rows in ROWS.items():
        marker = R / f"CELL_{cell}_DONE"
        c = out["cells"][cell] = {"rows": {}, "problems": [], "marker": None}
        if div and cell != "A":
            c["marker"] = "not run: PT-C diverged (design 7)"
            print(f"cell {cell}: not run, PT-C diverged (design 7); no marker", flush=True)
            continue
        if cell == "C" and (R / "C_SKIPPED").exists():
            c["marker"] = "not run: C_SKIPPED (design 7)"
            print("cell C: not run, RUNS/C_SKIPPED (design 7); no marker", flush=True)
            continue
        for row in rows:
            if div and row == "ptc":
                continue
            rec, bad = check_row(R / "plan", cell, row, a.card)
            c["rows"][row] = rec
            c["problems"] += bad
        if c["problems"]:
            fault = True
            c["marker"] = "kept, check failed" if marker.exists() else "not written"
            head = f"cell {cell}: CELL_{cell}_DONE exists but the check fails (kept; tell Lab)" if marker.exists() else f"cell {cell}: no marker"
            print(head, flush=True)
            for b in c["problems"]:
                print(f"  {b}", flush=True)
            continue
        if marker.exists():
            c["marker"] = "exists"
            print(f"cell {cell}: CELL_{cell}_DONE exists; rows {', '.join(c['rows'])} complete", flush=True)
        elif a.dry:
            c["marker"] = "would write"
            print(f"cell {cell}: rows {', '.join(c['rows'])} complete; CELL_{cell}_DONE would be written (--dry)", flush=True)
        else:
            tmp = marker.with_name(marker.name + ".tmp")
            tmp.write_text(utc() + "\n")
            os.replace(tmp, marker)
            c["marker"] = "written"
            print(f"cell {cell}: rows {', '.join(c['rows'])} complete; CELL_{cell}_DONE written", flush=True)
    if not a.dry:
        tmp = R / "cells.json.tmp"
        tmp.write_text(json.dumps(out, indent=1) + "\n")
        os.replace(tmp, R / "cells.json")
    return 1 if fault else 0


if __name__ == "__main__":
    sys.exit(main())
