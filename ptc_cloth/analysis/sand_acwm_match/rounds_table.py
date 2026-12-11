#!/usr/bin/env python3
"""sand_acwm_match rounds 1-2: stop step and gate values of every candidate (read only, CPU).

Usage: python -I -B rounds_table.py CANDS.json
CANDS.json: [{"round": 1, "name": "...", "dir": "<candidate folder>"}, ...] with paths
relative to DINO_WORK (the folder that holds AGENTS.md).
Prints markdown tables and the sha256 of every file a number was taken from.
"""
import hashlib
import json
import math
import re
import sys
from pathlib import Path


def work_root():
    p = Path(__file__).absolute().parent
    while not (p / "AGENTS.md").exists():
        if p == p.parent:
            sys.exit("AGENTS.md not found above this file")
        p = p.parent
    return p


ROOT = work_root()
SOURCES = {}


def load(path):
    if not path.is_file():
        return None
    raw = path.read_bytes()
    SOURCES[str(path.relative_to(ROOT))] = hashlib.sha256(raw).hexdigest()
    return json.loads(raw)


def markers(d):
    out = {}
    for p in sorted(d.iterdir()):
        if p.name.startswith(("STOP_", "ERROR_")) or p.name == "SCENE_DONE":
            raw = p.read_bytes()
            SOURCES[str(p.relative_to(ROOT))] = hashlib.sha256(raw).hexdigest()
            out[p.name] = raw.decode("utf-8", "replace").strip()
    return out


def pf(ok):
    return "pass" if ok else "FAIL"


def smoke_row(s):
    if s is None:
        return None
    a = s["V-action"]
    rel, p = a["relative_difference"], a["ours"]["outside_table_share"]
    n = s["per"] * len(s["amounts"])
    share_ok = (abs(rel["outside_table_share"]) <= 0.10
                or abs(p - a["acwm"]["outside_table_share"]) <= 2 * math.sqrt(p * (1 - p) / n))
    act_ok = share_ok and all(abs(v) <= 0.10 for k, v in rel.items() if k != "outside_table_share")
    over = {k: v for k, v in s["V-settle"]["far_change_max"].items() if v > 0.02}
    return {
        "settle_max": s["V-settle"]["max_change"], "settle_ok": s["V-settle"]["passed"], "settle_over": over,
        "amount_ok": s["V-amount"]["passed"], "mask_corr": s["V-mask"]["corr_px_n"], "mask_ok": s["V-mask"]["passed"],
        "count_ok": s["V-count"]["passed"], "action_ok": act_ok,
    }


def eye(path):
    """item 1 and item 2 of a locked V-look record, read from its headings"""
    f = ROOT / path
    raw = f.read_bytes()
    SOURCES[path] = hashlib.sha256(raw).hexdigest()
    out = []
    for word in ("표면", "덩어리"):
        m = re.findall(rf"^## .*{word}.*?(같은 꼴|다른 꼴)\s*$", raw.decode(), re.M)
        if len(m) != 1:
            sys.exit(f"{path}: item heading for {word} not found exactly once")
        out.append(m[0])
    return out


def stop_step(s):
    """step of design 35.3 at which the candidate stopped, and the numbers that stopped it"""
    m = s["marks"]
    if "STOP_colors" in m:
        c = s["colors_raw"]
        return 3, f"V-color: 모래 pixel {c['sand_px']}, 색 중앙값 {c['sand_median_rgb']} (Real {c['target']['sand']}, 허용 {c['tolerance']:.0f})"
    if "STOP_smoke" in m:
        over = s["smoke"]["settle_over"]
        return 3, "V-settle: " + ", ".join(f"{k} {v:.4f}" for k, v in over.items()) + " (한계 0.02)"
    if "STOP_contact" in m:
        bad = [f"{a} {k} {o:.3f} (Real {r:.3f}, diff {d:+.3f}, tol {t:.3f}, n {n})"
               for a, k, o, r, d, t, ok, n in s["cells"] if not ok]
        if not s["C2"]["passed"]:
            bad.append(f"C2 rise {s['C2']['rise']:.3f} (Real {s['C2']['original_rise']:.3f})")
        return 4, "; ".join(bad)
    if "SCENE_DONE" not in m:
        sys.exit(f"{s['name']}: no marker")
    if s["areas"] is not True:
        return 5, "area ratio outside the band"
    if s["eyes"] and any(v != "같은 꼴" for e in s["eyes"].values() for v in e):
        who = "; ".join(f"{k}: 1 {e[0]}, 2 {e[1]}" for k, e in s["eyes"].items())
        return 6, "V-look-acwm: " + who
    sys.exit(f"{s['name']}: passed every step or no eye record; check by hand")


def contact_cells(c):
    rows = []
    q = c["paired20"]["compare"]
    for k in ("E_c", "F_c"):
        m = q[k]
        rows.append(("paired20", k, m["ours_mean"], m["original_mean"], m["mean_paired_diff"], m["tolerance"],
                     m["passed"], m["pairs"]))
    for grp in ("C1_training_amounts", "C1_judged_amounts"):
        for amount, v in c[grp].items():
            n = c["amounts"][amount]["summary"]["episodes"]
            for k in ("E_c", "F_c"):
                m = v[k]
                rows.append((amount, k, m["ours"], m["original"], m["diff"], m["tolerance"], m["passed"], n))
    return rows


def main():
    cands = json.loads(Path(sys.argv[1]).read_text())
    summary, contact_tables, area_rows, smoke_rows = [], [], [], []
    for cand in cands:
        d = ROOT / cand["dir"]
        name, rnd = cand["name"], cand["round"]
        marks = markers(d)
        colors = load(d / "colors_cfg.json")
        vcam = load(d / "vcam" / "v_cam.json")
        smoke = smoke_row(load(d / "smoke" / "checks.json"))
        contact = load(d / "contactgate" / "contact_gate.json")
        areas = load(d / "sheet" / "areas" / "areas.json")
        card = load(d / "card.json")
        times = load(d / "time.json")
        tex = load(d / "texture" / "texture.json")
        summary.append({
            "round": rnd, "name": name, "dir": cand["dir"], "marks": marks,
            "host": cand["dir"].split("gate_copies/")[1].split("/")[0] if "gate_copies/" in cand["dir"] else "이 머신",
            "colors": None if colors is None else colors["passed"],
            "vcam": None if vcam is None else vcam["passed"],
            "smoke": smoke,
            "contact": None if contact is None else contact["passed"],
            "guard": None if contact is None else contact.get("render_guard"),
            "C2": None if contact is None else contact["C2"],
            "areas": None if areas is None else areas["passed_all"],
            "colors_raw": colors,
            "texture": None if tex is None else (tex["ours"]["median"], tex["original_calib20"]["median"], tex["ours"]["n"],
                                                 tex["original_calib20"]["n"]),
            "cells": [] if contact is None else contact_cells(contact),
            "hours": None if times is None else (times["hours_per_host_with_encoding"], times["rule_hours"]),
            "eyes": {k: eye(v) for k, v in cand.get("eyes", {}).items()},
        })
        if smoke:
            smoke_rows.append((rnd, name, smoke))
        if contact:
            contact_tables.append((rnd, name, contact_cells(contact)))
        if areas:
            area_rows.append((rnd, name, areas["ratios"], areas["calib_pairs_kept"]))

    print("## Stop step (design 35.3)\n")
    print("step: 2 생성 시간, 3 smoke 확인, 4 접촉 gate, 5 넓이 비, 6 V-look-acwm\n")
    print("| round | candidate | host | 생성 시간 h (한계) | stop step | 멈추게 한 값 |")
    print("|---|---|---|---|---|---|")
    for s in summary:
        step, why = stop_step(s)
        hours = "-" if s["hours"] is None else f"{s['hours'][0]:.2f} ({s['hours'][1]})"
        print(f"| {s['round']} | {s['name']} | {s['host']} | {hours} | {step} | {why} |")
    print("\n## Markers\n")
    for s in summary:
        print(f"- round {s['round']} `{s['name']}` ({s['host']}; `{s['dir']}`)")
        for k, v in s["marks"].items():
            print(f"  - {k}: {v}")
    print("\n## Pass/fail by stage\n")
    print("| round | candidate | V-color | V-cam | smoke checks | contact (paired20 / train / judged / C2) | guard (m / m_ref) | area ratios |")
    print("|---|---|---|---|---|---|---|---|")
    for s in summary:
        sm = s["smoke"]
        if sm is None:
            smtxt = "-"
        else:
            bad = [k for k, ok in (("V-settle", sm["settle_ok"]), ("V-amount", sm["amount_ok"]), ("V-mask", sm["mask_ok"]),
                                   ("V-count", sm["count_ok"]), ("V-action", sm["action_ok"])) if not ok]
            smtxt = "pass" if not bad else "FAIL " + ", ".join(bad)
        c = s["contact"]
        ctxt = "-" if c is None else " / ".join(pf(c[k]) for k in ("C1_paired20", "C1_training", "C1_judged", "C2"))
        g = s["guard"]
        gtxt = "-" if not g else f"{pf(g['passed'])} ({g['m']:.3f} / {g['m_ref']:.3f})"
        print(f"| {s['round']} | {s['name']} | {'-' if s['colors'] is None else pf(s['colors'])} | "
              f"{'-' if s['vcam'] is None else pf(s['vcam'])} | {smtxt} | {ctxt} | {gtxt} | "
              f"{'-' if s['areas'] is None else pf(s['areas'])} |")

    print("\n## Smoke values\n")
    print("| round | candidate | V-settle max change (limit 0.02) | over the limit | V-mask corr (limit 0.9) |")
    print("|---|---|---|---|---|")
    for rnd, name, sm in smoke_rows:
        over = ", ".join(f"{k} {v:.4f}" for k, v in sm["settle_over"].items()) or "-"
        print(f"| {rnd} | {name} | {sm['settle_max']:.4f} | {over} | {sm['mask_corr']:.4f} |")

    print("\n## Contact values: ours vs Real (ACWM original)\n")
    print("`diff` = ours - Real. `tol` 은 gate 가 쓴 허용 폭 (2 표준 오차). 한쪽 조건이라 diff >= 0 이거나 |diff| <= tol 이면 pass.\n")
    print("| round | candidate | group | quantity | ours | Real | diff | tol | n | gate |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for rnd, name, rows in contact_tables:
        for amount, k, ours, real, diff, tol, ok, n in rows:
            print(f"| {rnd} | {name} | {amount} | {k} | {ours:.3f} | {real:.3f} | {diff:+.3f} | {tol:.3f} | {n} | {pf(ok)} |")
    print("\n| round | candidate | C2: E_c rise a100 -> a220 (ours) | Real | limit | gate |")
    print("|---|---|---|---|---|---|")
    for s in summary:
        if s["C2"]:
            c2 = s["C2"]
            print(f"| {s['round']} | {s['name']} | {c2['rise']:.3f} | {c2['original_rise']:.3f} | within 0.1 | {pf(c2['passed'])} |")

    print("\n## Area ratios: ours / Real (median over episodes)\n")
    print("| round | candidate | pairs | quantity | ours | Real | ratio | band | gate |")
    print("|---|---|---|---|---|---|---|---|---|")
    for rnd, name, ratios, n in area_rows:
        for k, v in ratios.items():
            print(f"| {rnd} | {name} | {n} | {k} | {v['ours']:.1f} | {v['original']:.1f} | {v['ratio']:.3f} | "
                  f"{v['band'][0]}-{v['band'][1]} | {pf(v['passed'])} |")

    print("\n## Texture (design 38.2, narrative, no gate)\n")
    print("frame 0 모래 안쪽의 3 x 3 high-pass 밝기 표준편차의 중앙값\n")
    print("| round | candidate | ours | n (frame) | Real (calib20) | n (frame) |")
    print("|---|---|---|---|---|---|")
    for s in summary:
        if s["texture"]:
            o, r, no, nr = s["texture"]
            print(f"| {s['round']} | {s['name']} | {o:.2f} | {no} | {r:.2f} | {nr} |")

    print("\n## Sources (sha256)\n")
    for k, v in sorted(SOURCES.items()):
        print(f"- `{k}` {v}")


if __name__ == "__main__":
    main()
