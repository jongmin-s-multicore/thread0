"""PT-C mechanism, outside runner v2: two checks of F2c's c.json added to pm_outside.py (Engineer V of SHA256SUMS_pm_outside 46e27070, 2026-12-08;
design results/lab/design/20261208_ptc_mechanism/design.md 20, 37, 44; Coder). dino_wm env. pm_outside.py is used unchanged; see README_pm_outside_v2.md.

  csha   (outside, CPU) a copied file's sha256 against the shipped inputs.json: run_pm_outside_v2.sh checks F2c's c.json (copied from f2c_c.json) with it
         before every F2c step
  f2cdev (outside, CPU) from the F2c benches tried (pm_f2c_v2.py bench; first the diagnosis devices, then with device 3 added if that one was not finite):
         <dir>/f2c_vbench.json (design 47, Designer 2026-12-08: the diagnosis devices, their bench's finite flag and last-step loss terms, the device
         added, the 37.2 rule line) and <dir>/devices.json ({"devices"} or {"skipped": true}, "why" naming f2c_vbench.json, "record", "attempts")
  vback  (this machine, CPU) pm_outside.py vback, and for F2c also: the returned config.json's c_file.sha256 equals the sha256 of this machine's
         runs/ptc_mech/f2c_s0/c.json (record keys c_file_sha256_equal, c_file_sha256_expected; passed needs both)
Every other command (prep, refs, tokref, run, early, pack) is passed to pm_outside.py's main.
usage:
  python results/ptc_mech/pm_outside_v2.py csha --refdir $DINO_WORK/outside_refs --name f2c_c.json --file <run records>/c.json
  python results/ptc_mech/pm_outside_v2.py vback --row F2c --seed 0 --run <returned run folder> --out <json>
"""
import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("pm_outside", HERE / "pm_outside.py")
PO = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(PO)
C_REF = Path(os.environ.get("PM_F2C_C_REF") or PO.ROOT / "runs" / "ptc_mech" / "f2c_s0" / "c.json")


def cmd_csha(a):
    man = json.load(open(Path(a.refdir) / "inputs.json"))
    want = man.get("sha256", {}).get(a.name)
    if want is None:
        print(f"csha: {a.name} is not in {a.refdir}/inputs.json", flush=True)
        return 3
    got = PO.sha256(Path(a.file))
    ok = got == want
    print(f"csha {a.name}: {'equal' if ok else 'DIFFERENT'} ({Path(a.file).name})", flush=True)
    return 0 if ok else 3


RULE_37_2 = ("V-bench-F2c (학습 전): 고른 장치로 500 step bench 를 λ = 1 로 고정해서 (장치 2 를 끄고) 한다. loss 가 유한하지 않으면 장치 3 을 더해 bench 를 "
             "한 번 더 한다. 그것도 유한하지 않으면 F2c 를 하지 않고 Lab 에 알린다 (F2c 는 \"하지 않음 (bench 발산)\").")


def bench_entry(b):
    j = json.load(open(b))
    return {"file": Path(b).name, "devices": j.get("devices"), "finite": bool(j.get("finite")), "lambda_held": j.get("lambda_held"), "steps": j.get("steps"),
            "last_step": j.get("last_step")}


def cmd_f2cdev(a):
    """devices.json and the V-bench record f2c_vbench.json (design 47) from the benches tried, in order: the diagnosis devices' bench, then the bench with
    device 3 added (only when the first was not finite and device 3 was not among the diagnosis devices)"""
    out = Path(a.dir)
    diag = sorted(int(x) for x in a.diag.split(","))
    tried = [bench_entry(b) for b in a.bench]
    if not tried or tried[0]["devices"] != diag:
        raise SystemExit(f"f2cdev: the first bench must be the diagnosis devices {diag}")
    if len(tried) > 1 and (tried[0]["finite"] or 3 in diag or tried[1]["devices"] != diag + [3] or len(tried) > 2):
        raise SystemExit("f2cdev: a second bench only after a non-finite first one, with device 3 added to the diagnosis devices")
    if tried[0]["finite"]:
        devs, added = diag, None
    elif len(tried) == 2 and tried[1]["finite"]:
        devs, added = diag + [3], 3
    else:
        devs, added = None, (3 if len(tried) == 2 else None)
    rec = {"record": "V-bench-F2c (design 37.2, 47)", "rule_line_37_2": RULE_37_2, "diagnosis_devices": diag, "diagnosis_bench": tried[0],
           "added_device": added, "added_bench": tried[1] if len(tried) == 2 else None, "devices": devs, "skipped": devs is None,
           "utc": PO.utc()}
    PO.write_json(out / "f2c_vbench.json", rec)
    why = ("V-bench-F2c finite with the diagnosis devices" if devs == diag else
           "V-bench-F2c not finite with the diagnosis devices; finite with device 3 added (37.2)" if devs else
           "V-bench-F2c not finite (37.2): 하지 않음 (bench 발산)") + "; see f2c_vbench.json"
    attempts = [{"devices": t["devices"], "finite": t["finite"], "bench": t["file"]} for t in tried]
    dj = ({"devices": devs} if devs else {"skipped": True}) | {"why": why, "record": "f2c_vbench.json", "attempts": attempts}
    PO.write_json(out / "devices.json", dj)
    print(f"f2cdev: devices {devs if devs else 'skipped'}", flush=True)
    return 0


def cmd_vback(argv):
    a = argparse.Namespace(**argv)
    rc = PO.main(["vback", "--row", a.row, "--seed", str(a.seed), "--run", a.run, "--out", a.out])
    if a.row != "F2c" or not Path(a.out).exists():
        return rc
    rec = json.load(open(a.out))
    c = json.load(open(Path(a.run) / "config.json"))
    got = (c.get("c_file") or {}).get("sha256")
    want = PO.sha256(C_REF) if C_REF.exists() else None
    rec.update(c_file_sha256_expected=want, c_file_sha256_equal=bool(want is not None and got == want),
               c_file_check="F2c config c_file.sha256 == sha256 of this machine's runs/ptc_mech/f2c_s0/c.json (Engineer, 2026-12-08)")
    rec["passed"] = bool(rec.get("passed") and rec["c_file_sha256_equal"])
    PO.write_json(a.out, rec)
    print(f"vback v2 F2c c_file: equal {rec['c_file_sha256_equal']}; passed {rec['passed']}", flush=True)
    return 0 if rec["passed"] else 3


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["csha"]:
        ap = argparse.ArgumentParser(prog="pm_outside_v2.py csha")
        ap.add_argument("--refdir", required=True)
        ap.add_argument("--name", required=True)
        ap.add_argument("--file", required=True)
        return cmd_csha(ap.parse_args(argv[1:]))
    if argv[:1] == ["f2cdev"]:
        ap = argparse.ArgumentParser(prog="pm_outside_v2.py f2cdev")
        ap.add_argument("--dir", required=True)
        ap.add_argument("--diag", required=True)
        ap.add_argument("bench", nargs="+")
        return cmd_f2cdev(ap.parse_args(argv[1:]))
    if argv[:1] == ["vback"]:
        ap = argparse.ArgumentParser(prog="pm_outside_v2.py vback")
        ap.add_argument("--row", required=True, choices=sorted(PO.ROWS))
        ap.add_argument("--seed", type=int, required=True)
        ap.add_argument("--run", required=True)
        ap.add_argument("--out", required=True)
        return cmd_vback(vars(ap.parse_args(argv[1:])))
    return PO.main(argv)


if __name__ == "__main__":
    sys.exit(main())
