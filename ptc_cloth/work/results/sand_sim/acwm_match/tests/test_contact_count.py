"""Test of contact_count.py and path_stats_gen.py's neighbour contact_reach.py is not tested here (analysis script). Design 20261209_sand_acwm_match 31; Coder0 2026-12-09. CPU, dino_wm env, no GPU, no model.
Synthetic frames: a sand disk (radius 0.8, on the table plane) painted into a frame of the scene's camera (the pixels whose back-projected points lie in the disk), a plate at a chosen distance.
  1 SHA256SUMS_contact_count holds the files; the passed gen_acwm v6 files are not touched
  2 projection round trip: the painted pixels back-project into the disk (radius within 0.03), both scenes; the pixel areas add up to the disk's area within 5 %
  3 contact by distance: the plate's front face 0.03 from the disk: area rule (delta 0.1, A_min 0.02) contact; 0.08: area below A_min (the disk's thin cap) so no contact although a pixel is within delta (an
    "any pixel" rule would count it); 0.2: none. The plate turned round (its back to the sand) does not count (the front face is 0.08 away: below A_min). Both scenes.
  4 episode rule and numbers: contact frames 3 -> contact episode, 2 -> not; E_c, E_c1 and F_c of a made-up list; the window (W1 = frames 20-60) reads only those frames; sensitivity keys
  5 the `episodes` command: mp4 + .meta json (poses, particles_on_board) -> summary, summary_w1, particle_rule keys, the frame agreement with the pixel rule; the `original` command on 2 ACWM episodes writes the keys
usage: CUDA_VISIBLE_DEVICES= systemd-run --user --scope -q -p MemoryMax=6G -p MemorySwapMax=0 python3 results/lab/shared/coder/run_test_clean.py -- \
         envs/dino_wm/bin/python results/sand_sim/acwm_match/tests/test_contact_count.py
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
AM = HERE.parent
ROOT = AM.parents[2]
sys.path.insert(0, str(AM))
TD = Path(tempfile.mkdtemp(prefix="contact_", dir=os.environ.get("TMPDIR") or None))
FAILS, N = [], [0]


def check(name, ok, info=""):
    N[0] += 1
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f"  ({str(info)[-500:]})" if (not ok and str(info)) else ""), flush=True)
    if not ok:
        FAILS.append(name)


import contact_count as C  # noqa: E402

SAND = {"acwm": (20, 160, 240), "sand_sim": (200, 160, 60)}
BG = {"acwm": (176, 176, 176), "sand_sim": (100, 100, 100)}
DISK_R = 0.8


def disk_frame(scene):
    """a frame of the scene whose sand pixels are exactly those whose back-projected point is within DISK_R of the table-plane origin"""
    sc = C.SCENES[scene]
    ys, xs = np.mgrid[0:sc["H"], 0:sc["W"]]
    full = np.ones((sc["H"], sc["W"]), bool)
    q, area = C.plane_points(full, sc)
    inside = np.hypot(q[:, 0], q[:, 1]) <= DISK_R
    f = np.zeros((sc["H"], sc["W"], 3), np.uint8)
    f[:] = BG[scene]
    f.reshape(-1, 3)[inside] = SAND[scene]
    return f, q[inside], area[inside]


def plate_pose(scene, gap, facing_sand=True):
    """pose (x, z, yaw) of a plate whose front face is `gap` away from the disk's nearest edge (the plate on the -z side with yaw 0 faces +z, towards the disk); facing_sand False: the plate's back to the disk"""
    th = C.SCENES[scene]["thick"]
    if facing_sand:
        return (0.0, -(DISK_R + gap) - th / 2, 0.0)
    return (0.0, -(DISK_R + gap) - th / 2, np.pi)               # the face points to -z, away from the disk


def t1():
    p = subprocess.run(["sha256sum", "-c", "SHA256SUMS_contact_count"], cwd=AM, capture_output=True, text=True)
    check("1 SHA256SUMS_contact_count", p.returncode == 0, p.stdout + p.stderr)
    names = {l.split()[1] for l in open(AM / "SHA256SUMS_contact_count") if l.strip()}
    check("1 files", names == {"contact_count.py", "contact_reach.py", "tests/test_contact_count.py", "README_contact_count.md"}, names)
    p = subprocess.run(["sha256sum", "-c", "SHA256SUMS_gen_acwm_v6"], cwd=AM, capture_output=True, text=True)
    check("1 the passed gen_acwm v6 files unchanged", p.returncode == 0, p.stdout + p.stderr)


def t2_4():
    for scene in ("acwm", "sand_sim"):
        f, q, area = disk_frame(scene)
        check(f"2 {scene}: the painted pixels back-project into the disk (max radius {np.hypot(q[:, 0], q[:, 1]).max():.3f}); their areas add up to the disk's area within 5 % ({area.sum():.3f} of {np.pi * DISK_R ** 2:.3f})",
              len(q) > 500 and np.hypot(q[:, 0], q[:, 1]).max() <= DISK_R + 0.03 and abs(area.sum() / (np.pi * DISK_R ** 2) - 1) <= 0.05, (len(q), area.sum()))
        res = {}
        for gap in (0.03, 0.08, 0.2):
            n = C.near_sand([f], [plate_pose(scene, gap)], scene)
            res[gap] = {k: v[0] for k, v in n.items()}
        a = {g: (res[g]["area_01"] >= C.A_MIN) for g in res}
        check(f"3 {scene}: the front face 0.03 / 0.08 / 0.2 from the sand: contact, no contact (cap below A_min), no contact", a == {0.03: True, 0.08: False, 0.2: False}, res)
        check(f"3 {scene}: at 0.08 a pixel is within delta (an any-pixel rule would count it) and at 0.2 none; within 0.05 only at 0.03", res[0.08]["px_01"] > 0 and res[0.2]["px_01"] == 0 and res[0.03]["area_005"] > 0
              and res[0.08]["area_005"] == 0, res)
        nb = C.near_sand([f], [plate_pose(scene, 0.03, facing_sand=False)], scene)
        check(f"3 {scene}: the plate with its back to the sand (the front face is thickness + gap away) is no contact", nb["area_01"][0] < C.A_MIN, nb)
        seq = [0.2, 0.03, 0.03, 0.03, 0.2]
        near = C.near_sand([f] * 5, [plate_pose(scene, g) for g in seq], scene)
        st = C.episode_stats(near)
        st2 = C.episode_stats(C.near_sand([f] * 4, [plate_pose(scene, g) for g in (0.2, 0.03, 0.03, 0.2)], scene))
        check(f"3 {scene}: an episode with 3 contact frames is a contact episode, with 2 is not", st["contact_frames"] == 3 and st["contact_episode"] is True and st2["contact_frames"] == 2 and st2["contact_episode"] is False
              and st2["contact_episode_ge1"] is True, (st, st2))
    near = {"area_005": [0.0] * 70, "area_01": [0.0] * 20 + [0.05] * 10 + [0.0] * 40, "px_01": [0] * 70}
    inside = C.episode_stats(near, window=(20, 60))
    outside = C.episode_stats(near, window=(40, 60))
    rows = [{"near": near, **C.episode_stats(near)}, {"near": {"area_005": [0.0] * 70, "area_01": [0.0] * 70, "px_01": [0] * 70}, **C.episode_stats({"area_005": [0.0] * 70, "area_01": [0.0] * 70})},
            {"near": {"area_005": [0.0] * 70, "area_01": [0.05, 0.05] + [0.0] * 68, "px_01": [0] * 70}, **C.episode_stats({"area_005": [0.0] * 70, "area_01": [0.05, 0.05] + [0.0] * 68})}]
    s = C.summary(rows)
    check("4 window: frames 20-60 hold the 10 contact frames, 40-60 none; summary: E_c 1/3, E_c1 2/3, F_c = (10/70 + 0 + 2/70) / 3",
          inside["contact_frames"] == 10 and outside["contact_frames"] == 0 and abs(s["E_c"] - 1 / 3) < 1e-9 and abs(s["E_c1"] - 2 / 3) < 1e-9 and abs(s["F_c"] - (10 / 70 + 0 + 2 / 70) / 3) < 1e-9
          and s["episodes"] == 3 and s["E_c_se"] > 0, s)
    sens = C.sensitivity(rows)
    check("4 sensitivity keys: delta 0.05 and 0.1 x A_min 0, 0.005, 0.02, 0.1; delta 0.1 A_min 0.02 equals the default summary", len(sens) == 8 and "delta_0.1_amin_0.02" in sens and sens["delta_0.1_amin_0.02"] == C.summary_for(rows), sorted(sens))


def t5():
    root = TD / "gen"
    scene = "acwm"
    f, _, _ = disk_frame(scene)
    far = np.full_like(f, BG[scene])
    d = root / "a100_test"
    (d / ".meta").mkdir(parents=True)
    poses = [plate_pose(scene, g) for g in [0.2, 0.03, 0.03, 0.03, 0.2, 0.2]]
    frames = np.stack([f] * 6)
    cmd = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{f.shape[1]}x{f.shape[0]}", "-r", "10", "-i", "-", "-c:v", "libx264", "-crf", "8", "-pix_fmt", "yuv420p", str(d / "episode_00000.mp4")]
    subprocess.run(cmd, input=frames.tobytes(), check=True)
    json.dump({"video_path": "episode_00000.mp4", "poses": [list(map(float, p)) for p in poses], "particles_on_board": [0, 12, 15, 11, 0, 0]}, open(d / ".meta" / "episode_00000.json", "w"))
    out = TD / "gen.json"
    p = subprocess.run([sys.executable, str(AM / "contact_count.py"), "episodes", "--scene", "acwm", "--root", str(root), "--splits", "a100_test", "--out", str(out)], capture_output=True, text=True,
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
    j = json.load(open(out)) if out.exists() else {}
    s = j.get("splits", {}).get("a100_test", {})
    e = (s.get("episodes") or [{}])[0]
    check("5 episodes command: one split, E_c 1 and F_c 0.5 (3 of 6 frames), summary_w1, the particle rule keys and a frame agreement of 1.0 with the pixel rule (mp4 compression kept the mask)",
          p.returncode == 0 and s.get("summary", {}).get("E_c") == 1.0 and abs(s["summary"]["F_c"] - 0.5) < 1e-9 and "summary_w1" in s and e.get("particle_rule", {}).get("key") == "particles_on_board"
          and e["particle_rule"]["frames_ge_10"] == 3 and e["particle_rule"]["episode_ge_10"] is True and e["particle_rule"]["agree_with_pixel_rule_ge10"] == 1.0
          and s.get("frame_agreement_pixel_vs_particle_ge10") == 1.0 and set(s["sensitivity"]) >= {"delta_0.1_amin_0.02"} and j.get("w1_frames") == [20, 60], (p.stdout[-300:], p.stderr[-500:], s.get("summary")))
    out2 = TD / "orig.json"
    p = subprocess.run([sys.executable, str(AM / "contact_count.py"), "original", "--split", "ind_train", "--n", "2", "--out", str(out2)], capture_output=True, text=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
    o = json.load(open(out2)) if out2.exists() else {}
    check("5 original command on 2 ACWM episodes: summary, summary_w1, sensitivity, per-episode arrays of 64 frames", p.returncode == 0 and o.get("summary", {}).get("episodes") == 2 and "summary_w1" in o
          and len(o["episodes"][0]["near"]["area_01"]) == 64 and len(o["sensitivity"]) == 8, (p.stdout[-200:], p.stderr[-500:]))


try:
    for t in (t1, t2_4, t5):
        try:
            t()
        except Exception as e:  # noqa: BLE001
            import traceback
            check(f"{t.__name__} raised", False, f"{type(e).__name__}: {e} {traceback.format_exc()[-700:]}")
finally:
    shutil.rmtree(TD, ignore_errors=True)
print(f"{N[0] - len(FAILS)}/{N[0]} passed" + (f"; FAILED: {FAILS}" if FAILS else ""))
sys.exit(1 if FAILS else 0)
