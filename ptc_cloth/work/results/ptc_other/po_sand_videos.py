"""Push Sand videos, step 2: mp4 from the drawn frames of po_sand_vframes.py (design results/lab/design/20261208_ptc_other_datasets/design.md 7; Lab
2026-12-08; Coder2). numpy + OpenCV + ffmpeg, CPU, any machine. No value is computed.
Panels GT | DINO-WM | PT-C, native 224 px side by side with no gaps; the only text is a small black box with white text at each panel's top left (the formula
of the lab's videos): "GT InD" / "GT OoD", "DINO-WM", "PT-C". 13 frames at 3 fps with the last frame held for 3 frames; half_speed/ repeats every frame.
Boards: rollout/ (rollout of steps 4-12) and one_step/ (one-step predictions); frames 0-3 of the model panels are the decoded real frames in both.
Outputs (never overwritten): <out>/<board>/<group>_<episode>.mp4, half_speed/, grid.mp4 (all eight episodes stacked), png/<name>_step<04|08|12>.png;
<out>/videos.json (inputs, sha256) and README.md.
usage: python results/ptc_other/po_sand_videos.py --frames <PO_RUNS>/sand/vframes/frames.npz --out runs/ptc_other/sand/videos
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

FPS, HOLD = 3, 3
BOARDS = {"rollout": ("dino_roll", "ptc_roll"), "one_step": ("dino_one", "ptc_one")}
STEPS = (4, 8, 12)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def label_box(img, text):
    img = np.ascontiguousarray(img).copy()
    ph = img.shape[0]
    scale, thick, pad = ph / 500, max(1, round(ph / 224)), max(2, round(ph / 112))
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    cv2.rectangle(img, (0, 0), (tw + 2 * pad, th + base + 2 * pad), (0, 0, 0), -1)
    cv2.putText(img, text, (pad, pad + th), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), thick, cv2.LINE_AA)
    return img


def write_mp4(frames, path, repeat=1):
    seq = [f for f in frames for _ in range(repeat)] + [frames[-1]] * (HOLD * repeat)
    H, W = seq[0].shape[:2]
    cmd = ["ffmpeg", "-n", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
           "-c:v", "libx264", "-crf", "16", "-preset", "slow", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]
    subprocess.run(cmd, input=np.ascontiguousarray(np.stack(seq)).tobytes(), check=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    side = Path(a.frames + ".sha256")
    if not side.exists() or side.read_text().split()[0] != sha256(a.frames):
        raise SystemExit(f"{a.frames}: no .sha256 beside it, or it differs")
    z = np.load(a.frames, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    assert meta["check"]["passed"], "the frames did not pass the check against the evaluation"
    group, names = [str(x) for x in z["group"]], [str(x) for x in z["episode"]]
    out = Path(a.out)
    if (out / "videos.json").exists():
        raise SystemExit(f"{out}: videos.json exists: never overwritten")
    rec = {"frames": {"path": str(Path(a.frames).resolve()), "sha256": sha256(a.frames)}, "code_sha256": {"po_sand_videos.py": sha256(__file__)},
           "fps": FPS, "hold_frames": HOLD, "panels": ["GT", "DINO-WM", "PT-C"], "videos": []}
    tag = {"ind": "InD", "ood": "OoD"}
    for board, (dk, pk) in BOARDS.items():
        d = out / board
        (d / "half_speed").mkdir(parents=True, exist_ok=True)
        (d / "png").mkdir(parents=True, exist_ok=True)
        grid = []
        for i, (g, nm) in enumerate(zip(group, names)):
            frames = []
            for t in range(13):
                row = [label_box(z["gt"][i, t], f"GT {tag[g]}"), label_box(z[dk][i, t], "DINO-WM"), label_box(z[pk][i, t], "PT-C")]
                frames.append(np.concatenate(row, 1))
            stem = f"{g}_{os.path.splitext(nm)[0]}"
            write_mp4(frames, d / f"{stem}.mp4")
            write_mp4(frames, d / "half_speed" / f"{stem}.mp4", repeat=2)
            for k in STEPS:
                cv2.imwrite(str(d / "png" / f"{stem}_step{k:02d}.png"), cv2.cvtColor(frames[k], cv2.COLOR_RGB2BGR))
            grid.append(frames)
            rec["videos"].append({"board": board, "group": g, "episode": nm, "video": f"{board}/{stem}.mp4"})
        gframes = [np.concatenate([grid[i][t] for i in range(len(grid))], 0) for t in range(13)]
        write_mp4(gframes, d / "grid.mp4")
        write_mp4(gframes, d / "half_speed" / "grid.mp4", repeat=2)
    (out / "videos.json").write_text(json.dumps(rec, indent=1) + "\n")
    (out / "README.md").write_text(
        "# Push Sand 영상 (다른 dataset 설계 7절)\n\n"
        "칸은 GT | DINO-WM | PT-C 다. episode 는 ind_test 의 index 순서 처음 셋, ood_test 의 처음 다섯이다 (값을 보고 고르지 않았다). "
        "PT-C 는 seed 0 의 e30 (step 61,170), 두 model 칸은 같은 decoder (기준 DINO-WM 의 것) 로 그렸다.\n\n"
        "- `rollout/`: step 4–12 는 model 이 자기 출력을 이어 쓴 rollout. `one_step/`: step 4–12 는 실제 frame 에서 한 step 씩.\n"
        "- 두 판 모두 frame 0–3 의 model 칸은 실제 frame 을 encoder–decoder 로 그린 것이다.\n"
        "- 13 frame 을 3 fps 로 보이고 끝 frame 을 1 초 둔다. `half_speed/`, `grid.mp4` (여덟 episode), `png/` (step 4, 8, 12).\n"
        "- OoD 는 모래의 양이 학습 범위 밖 (2 배) 인 episode 다. 판정에 쓰지 않는 그림이다.\n")
    print(f"wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
