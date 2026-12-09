"""CPU test of ma_vdecode_v2.py with stand-ins for the lab modules and a made run folder (no result values). Coder1 2026-12-09."""
import json
import os
import sys
import tempfile
import types
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FAILS, N = [], [0]


def check(name, ok, info=""):
    N[0] += 1
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f"  ({str(info)[-300:]})" if not ok else ""), flush=True)
    if not ok:
        FAILS.append(name)


def mod(name, **kw):
    m = types.ModuleType(name)
    m.__dict__.update(kw)
    sys.modules[name] = m


FLIP = [0]  # pixels the stand-in decoder adds to the first frame of tokens that went through the round trip
BASE = [1000]  # 'sand' pixels of every frame
ORIG = []


def draw(dec, tok, dev):
    """BASE 'sand' pixels per frame; a call on tokens other than the cached ones adds FLIP pixels to frame 0"""
    img = np.zeros((len(tok), 64, 64), np.uint8)
    for f in img:
        f.reshape(-1)[:BASE[0]] = 1
    if not any(np.array_equal(tok, o) for o in ORIG):
        img[0].reshape(-1)[BASE[0]:BASE[0] + FLIP[0]] = 1
    return img


mod("lc6p_common", dino_env=lambda: None)
mod("edge_touch")
mod("gen_sand", sand_mask=lambda f: f > 0)
mod("lc6p_decoder", load_decoder=lambda p, dev: "dec")
mod("lc6p_vread", draw=draw)

td = tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR") or None)
T = Path(td.name)
os.environ.update(LP_ROOT=str(T), MA_RUNS=str(T / "runs"), SAND_STORE=str(T / "store"), MA_DEC=str(T / "decoder.pt"))
sys.path.insert(0, str(HERE.parent))
import ma_eval as M  # noqa: E402
import ma_vdecode_v2 as V  # noqa: E402

rng = np.random.default_rng(0)
(T / "runs" / "prep").mkdir(parents=True)
(T / "runs" / "decoder").mkdir()
(T / "decoder.pt").write_bytes(b"decoder")
amounts = ["a100", "a125"]
for x in amounts:
    tok = rng.normal(size=(3, 4, 5, 6)).astype(np.float16)
    np.save(T / "runs" / "prep" / f"tok_{x}.npy", tok)
    ORIG.extend(tok[i].copy() for i in range(3))
for cell, shift in (("single", 7.0), ("multi", -3.0)):
    (T / "store" / cell).mkdir(parents=True)
    np.savez(T / "store" / cell / "token_stats.npz", token_mean=np.full(6, shift * 1000, np.float32), token_std=np.full(6, 1e-3, np.float32))
np.savez(T / "runs" / "prep" / "prep.npz", meta=np.array(json.dumps({"amounts": amounts})))
emeta = {"decoder": {"sha256": M.sha256(T / "decoder.pt")}, "prep_sha256": M.sha256(T / "runs" / "prep" / "prep.npz")}
v1 = T / "runs" / "decoder" / "vdecode.json"
v1.write_text(json.dumps({"passed": False, "utc": "u"}))
out = T / "runs" / "decoder" / "vdecode_v2.json"
ENC = T / "runs" / "prep" / "encdec.npz"


def run(flip, base=1000):
    """B = base pixels in each of the 4 frames; A = B with flip pixels more in frame 0"""
    FLIP[0], BASE[0] = flip, base
    np.savez(ENC, meta=np.array(json.dumps(emeta)), **{f"px/encdec/{x}": np.full((3, 4), float(base)) for x in amounts})
    if out.exists():
        out.unlink()
    rc = V.main(["--device", "cpu"])
    return rc, json.load(open(out))


rc, r = run(1)
before = {p: M.sha256(p) for p in sorted(T.rglob("*")) if p.is_file() and p != out}
trips = [c for v in r["per_amount"].values() for c in v if c["path"] != "redraw"]
check("one pixel of a round trip passes (1 / 4000)", rc == 0 and r["passed"] and r["cells"] == r["cells_passing"] == 8 and r["found"]["max_frame_diff_px"] == 1
      and r["found"]["redraw_max_diff_px"] == 0, (rc, r["found"]))
check("two episodes x (redraw, single, multi) per amount", [len(r["per_amount"][x]) for x in amounts] == [6, 6], r["per_amount"])
check("differences counted", all(c["max_diff_px"] == 1 and c["frames_differing"] == 1 and c["sum_A_px"] == 4001 and c["sum_B_px"] == 4000
                                 and abs(c["rel_sum_diff"] - 1 / 4000) < 1e-12 for c in trips), trips[:1])
check("v1 kept in the record, rule of design 34", r["vdecode_v1"] == {"passed": False, "utc": "u"}
      and r["rule"] == {"design": 34, "max_frame_diff_px": 10, "max_rel_sum_diff": 1e-3})
rc, r = run(10, 3000)
check("10 px in a frame passes when the sum is within 1e-3 (10 / 12000)", rc == 0 and r["passed"], r["found"])
rc, r = run(11, 3000)
check("11 px in a frame fails (sum still within 1e-3), rc 1", rc == 1 and not r["passed"] and r["found"]["max_rel_sum_diff"] < 1e-3, r["found"])
rc, r = run(5, 1000)
check("5 px in a frame fails when the sum is over 1e-3 (5 / 4000)", rc == 1 and not r["passed"] and r["found"]["max_frame_diff_px"] == 5, r["found"])
check("sum B = 0: equal passes, other fails", V.cell_of(np.zeros(4), np.zeros(4))["passes"] and not V.cell_of(np.zeros(4), np.array([1.0, 0, 0, 0]))["passes"])
try:
    V.main(["--device", "cpu"])
    check("never overwritten", False)
except SystemExit:
    check("never overwritten", True)
run(1)
out.unlink()
check("the inputs are unchanged", before == {p: M.sha256(p) for p in sorted(T.rglob("*")) if p.is_file()})
keep = list(ORIG)
ORIG.clear()  # now every draw adds the pixels, the redraw too
rc, r = run(1)
check("the redraw is written, outside the rule", rc == 0 and r["found"]["redraw_max_diff_px"] == 1)
ORIG.extend(keep)
(T / "decoder.pt").write_bytes(b"other")
out.unlink()
try:
    V.main(["--device", "cpu"])
    check("another decoder stops", False)
except SystemExit:
    check("another decoder stops", not out.exists())
print(f"{N[0] - len(FAILS)}/{N[0]} passed" + (f"; FAILED: {FAILS}" if FAILS else ""))
raise SystemExit(1 if FAILS else 0)
