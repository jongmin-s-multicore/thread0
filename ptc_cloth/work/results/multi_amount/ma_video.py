"""sand_sim videos, step 2: mp4 from the frames of ma_video_frames.py (Lab 2026-12-09; Coder2). numpy + OpenCV + ffmpeg, CPU, any machine. No value is
computed or shown.
Panels GT | DINO-WM single | DINO-WM multi | PT-C single | PT-C multi, 224 px each side by side with no gaps; the only text is a small black box at each
panel's top left (po_sand_videos.label_box). The GT box also says the amount and the step: "GT 2.0x input" for frames 0-3, then "GT 2.0x k=12 W2"
(W1 k 1-9, W2 10-25, W3 26-50). Half speed: 3 fps with every frame twice (po_sand_videos.write_mp4), the last frame held.
Outputs (never overwritten): <out>/<amount>_<episode>.mp4 (five), grid.mp4 (the five stacked), png/<name>_k<09|25|50>.png, videos.json, README.md.
usage: python results/multi_amount/ma_video.py --frames <MA_RUNS>/sand/videos/frames --out <MA_RUNS>/sand/videos
"""
import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ptc_other"))
import po_sand_videos as PV  # noqa: E402  (label_box, write_mp4, sha256; passed, unchanged)

PANELS = (("DINOWM_single", "DINO-WM single"), ("DINOWM_multi", "DINO-WM multi"), ("PTC_single", "PT-C single"), ("PTC_multi", "PT-C multi"))
C4, KS = 4, (9, 25, 50)


def window(k):
    return "W1" if k <= 9 else "W2" if k <= 25 else "W3"


def gt_label(amount, t):
    a = f"GT {int(amount[1:]) / 100:.1f}x"
    return f"{a} input" if t < C4 else f"{a} k={t - C4 + 1} {window(t - C4 + 1)}"


def load(frames):
    """the four rows' frames: checked sha256, check passed, the same episodes, GT and decoder"""
    out, ref = {}, None
    for row, _ in PANELS:
        p = Path(frames) / f"frames_{row}.npz"
        side = Path(str(p) + ".sha256")
        if not p.exists() or not side.exists() or side.read_text().split()[0] != PV.sha256(p):
            raise SystemExit(f"{p}: missing, or no .sha256 beside it that matches")
        z = np.load(p, allow_pickle=False)
        m = json.loads(str(z["meta"]))
        if m["row"] != row or not m["check"]["passed"]:
            raise SystemExit(f"{p}: not the checked frames of {row}")
        d = {k: z[k] for k in ("gt", "model", "amount", "episode")}
        d["meta"], d["sha256"] = m, PV.sha256(p)
        if ref is None:
            ref = d
        elif not (np.array_equal(d["episode"], ref["episode"]) and np.array_equal(d["amount"], ref["amount"]) and np.array_equal(d["gt"], ref["gt"])
                  and m["sources_sha256"]["decoder"] == ref["meta"]["sources_sha256"]["decoder"] and d["model"].shape == ref["gt"].shape):
            raise SystemExit(f"{p}: other episodes, GT or decoder than {PANELS[0][0]}")
        out[row] = d
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    data = load(a.frames)
    out = Path(a.out)
    if (out / "videos.json").exists():
        raise SystemExit(f"{out}: videos.json exists: never overwritten")
    (out / "png").mkdir(parents=True, exist_ok=True)
    first = data[PANELS[0][0]]
    amounts, names = [str(x) for x in first["amount"]], [str(x) for x in first["episode"]]
    T = first["gt"].shape[1]
    rec = {"panels": ["GT"] + [lab for _, lab in PANELS], "fps": PV.FPS, "repeat": 2, "hold_frames": PV.HOLD, "frames": [0, T - 1],
           "frames_files_sha256": {r: data[r]["sha256"] for r, _ in PANELS},
           "checkpoints_sha256": {r: data[r]["meta"]["sources_sha256"]["checkpoint"] for r, _ in PANELS},
           "decoder_sha256": first["meta"]["sources_sha256"]["decoder"],
           "code_sha256": {"ma_video.py": PV.sha256(__file__), "po_sand_videos.py": PV.sha256(PV.__file__)}, "videos": []}
    grid = []
    for i, (am, nm) in enumerate(zip(amounts, names)):
        frames = [np.concatenate([PV.label_box(first["gt"][i, t], gt_label(am, t))] + [PV.label_box(data[r]["model"][i, t], lab) for r, lab in PANELS], 1)
                  for t in range(T)]
        stem = f"{am}_{os.path.splitext(nm)[0]}"
        PV.write_mp4(frames, out / f"{stem}.mp4", repeat=2)
        for k in KS:
            if C4 - 1 + k < T:
                cv2.imwrite(str(out / "png" / f"{stem}_k{k:02d}.png"), cv2.cvtColor(frames[C4 - 1 + k], cv2.COLOR_RGB2BGR))
        grid.append(frames)
        rec["videos"].append({"amount": am, "episode": nm, "video": f"{stem}.mp4"})
    PV.write_mp4([np.concatenate([g[t] for g in grid], 0) for t in range(T)], out / "grid.mp4", repeat=2)
    (out / "videos.json").write_text(json.dumps(rec, indent=1) + "\n")
    (out / "README.md").write_text(
        "# sand_sim 영상: 학습한 모래 양이 하나 (single) 와 셋 (multi)\n\n"
        "칸은 GT | DINO-WM single | DINO-WM multi | PT-C single | PT-C multi 다. seed 0 이고, PT-C 는 e30, DINO-WM 은 e15 다. "
        "네 model 칸은 같은 측정 decoder 로 그렸다. GT 는 data 의 frame 이다.\n\n"
        "- 처음 네 frame (input) 은 model 칸도 실제 frame 을 encoder–decoder 로 그린 것이다. 그 뒤는 model 이 자기 출력을 이어 쓴 rollout 이다.\n"
        "- k 는 rollout step 이다. W1 은 k 1–9, W2 는 10–25, W3 는 26–50 이다.\n"
        "- single 은 모래 양 1.0 배만, multi 는 0.75, 1.0, 1.5 배를 학습했다. 2.0 배와 3.0 배는 학습 범위 밖이다.\n"
        "- episode 는 양마다 시험 split 의 번호 순서 처음 것이다 (1.0 배 하나, 2.0 배 둘, 3.0 배 둘). 값을 보고 고르지 않았다.\n"
        "- 절반 속도다. `grid.mp4` 는 다섯 episode 를 위에서부터 쌓은 것이고, `png/` 는 k = 9, 25, 50 의 장면이다.\n")
    print(f"wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
