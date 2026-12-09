"""multi-amount training on sand_sim: the evaluation of the four rows (design results/lab/design/20261209_multi_amount/design.md 3, 4, 12, 18; Coder1 2026-12-08).
dino_wm env, cwd thread0-clothsize with repro/env.sh sourced.

prep  (GPU, once, no decoder) every test episode of <SAND_RAW>/<a>_test (metadata order; --eps for the reduction of design 14.2): model frames raw 0, 5, .., 270 (55) through
      ACWMPhysDataset(default_transform 224), their cache-path tokens (lc6p_common.encode, float16) -> <MA_RUNS>/prep/tok_<a>.npy; real = sand pixels
      (gen_sand.sand_mask) of the to_u8 frames; edge = the 512 px raw frame's mask touches the 2 px border (edge_touch.touches_edge); clip = False (the sand
      generator has no workspace clip) -> <MA_RUNS>/prep/prep.npz.
encdec (GPU, once, the measurement decoder) the cached tokens drawn (lc6p_decoder.load_decoder + lc6p_vread.draw) and counted -> <MA_RUNS>/prep/encdec.npz.
      V-decode (design 5): the first two episodes of every amount standardized and turned back with each cell's token statistics, drawn and counted again,
      must give the same counts -> <MA_RUNS>/decoder/vdecode.json {passed, utc, per amount}.
      Every row reads prep and encdec, so real and encdec are the same in every file.
eval  (GPU, after prep; full files after encdec) --row PTC_single|PTC_multi|DINOWM_single|DINOWM_multi --ckpt e<k>: rollout from the real frames to model frame 54 and one step at every model
      frame 4-54 (PT-C: the real frames 0-3 / k-4..k-1 with (q, p); DINO-WM: the real frame 3 / k-1, history 1; both from the cached tokens, DINO-WM with
      CachedTokens in the encoder's place as it was trained). Predicted tokens (PT-C de-standardized) are
      drawn by the same decoder and counted. z1 = mean squared token error of the one step, z1copy = (real k-1 - real k)^2, both in the standardized space of the
      row's data cell (<SAND_STORE>/<single|multi>/token_stats.npz) on the row's own token path.
      Design 23 (narrative, no decoder, raw un-standardized DINOv2 space for every row, targets = the cached real tokens): tokret_a(k) = <Pbar_a - Pbar_1.0,
      Ybar_a - Ybar_1.0> / ||Ybar_a - Ybar_1.0||^2 over the flattened patches x channels of the group means (tokret/<a> (55,)); tokmse/<a> (n, 55) = mean squared
      error of the rollout tokens.
      -> <MA_RUNS>/eval/<ROW>_<ckpt>.npz (the report's format) and <MA_RUNS>/eval/run_status_<ROW>.json (train_finished_utc, eval_utc per checkpoint).
      --tokens_only: no decoder (design 23's fallback): <ROW>_<ckpt>_tok.npz without px/encdec, px/roll, px/one.
Actions: raw (dx, dz, dyaw) z-scored per raw step with the row's training statistics (NaN -> 0), then steps 5t..5t+4 joined (15 per model step). PT-C:
config.json's action mean/std; DINO-WM: the slim.pt statistics that dino_model returns.
The training-side loading goes through sand_train (Coder0): swap(cell) BEFORE any lab module, then M.build for PT-C; dino_model(cell, weights, dev) for DINO-WM."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("LP_ROOT") or os.environ.get("DINO_WORK") or HERE.parents[1])
SAND_RAW = Path(os.environ.get("SAND_RAW") or "$DATA/data/sand_sim")
STORE = Path(os.environ.get("SAND_STORE") or ROOT / "data_ssd" / "sand_sim_train")
RUNS = Path(os.environ.get("MA_RUNS") or ROOT / "runs" / "multi_amount" / "sand")
TRAIN = Path(os.environ.get("MA_TRAIN") or ROOT / "train_runs" / "multi_amount")
DEC = Path(os.environ.get("MA_DEC") or TRAIN / "sand_decoder" / "decoder.pt")
AMOUNTS = ("a050", "a075", "a100", "a125", "a150", "a200", "a300")
ROWS = ("PTC_single", "PTC_multi", "DINOWM_single", "DINOWM_multi")
T, FS, C4 = 55, 5, 4
RAW = [FS * t for t in range(T)]
PTC_STEPS = {"e26": 53014, "e27": 55053, "e28": 57092, "e29": 59131, "e30": 61170}
DINO_CKPTS = ("e14", "e15")
BS_TOK = 55
ST_FILE = ROOT / "results" / "sand_sim" / "sand_train.py"
ONE_CHUNK = 64  # one-step windows per forward call


def sha256(p):
    import hashlib
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def utc(ts=None):
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ts))


def fresh(p):
    p = Path(p)
    if p.exists():
        raise SystemExit(f"{p} exists: never overwritten")
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def save_npz(p, arr):
    np.savez(str(p) + ".tmp.npz", **arr)
    os.replace(str(p) + ".tmp.npz", p)


# ------------------------------------------------------------------ shared pieces
def add_paths():
    for d in ("lc6_patch", "sand_sim", "lehami_cloth"):
        q = str(ROOT / "results" / d)
        if q not in sys.path:
            sys.path.insert(0, q)


def lab_env():
    """lc6p_common.dino_env (DINO-WM checkout on the path) and the sand helpers; -> (P, G, E). For a PT-C row call sand_train.swap before this."""
    add_paths()
    import lc6p_common as P
    P.dino_env()
    import edge_touch as E
    import gen_sand as G
    return P, G, E


def count_u8(G, u8):
    return np.array([G.sand_mask(f).sum() for f in u8], np.float64)


def draw(dec, tok, dev):
    """tokens (n, 196, 384) float -> uint8 frames by lc6p_vread.draw (float16 in, to_u8 out)"""
    import lc6p_vread as VR
    return VR.draw(dec, np.asarray(tok, np.float16), dev)


def dataset(split):
    from datasets.acwm_phys_dset import ACWMPhysDataset
    from datasets.img_transforms import default_transform
    return ACWMPhysDataset(str(SAND_RAW), split, transform=default_transform(224), normalize_action=False, action_dims=[0, 1, 2], action_format="raw")


def raw_actions(ds, i):
    """(275, 3) raw (dx, dz, dyaw) of the steps into model frames 1-54 and past the last one"""
    import torch
    a = torch.as_tensor(ds.actions[i], dtype=torch.float32)
    assert a.shape[0] >= T * FS and a.shape[1] == 3, a.shape
    return a[: T * FS]


def step_actions(raw, mean, std):
    """raw (b, 275, 3) -> (b, 55, 15): z-scored per raw step, NaN -> 0, steps 5t .. 5t + 4 joined"""
    import torch
    u = torch.nan_to_num((raw - torch.as_tensor(np.asarray(mean), dtype=torch.float32)) / torch.as_tensor(np.asarray(std), dtype=torch.float32), 0.0)
    return u.reshape(u.shape[0], T, FS * u.shape[2])


def raw512(ds, i):
    import decord
    r = decord.VideoReader(str(ds.split_path / ds.video_names[i]), num_threads=1)
    return r.get_batch(RAW).asnumpy()


# ------------------------------------------------------------------ prep
def cmd_prep(a):
    import torch
    P, G, E = lab_env()
    from cloth_size_eval import to_u8
    from train_cloth import load_cfg
    torch.set_num_threads(a.threads)
    dev = torch.device(a.device)
    out = fresh(RUNS / "prep" / "prep.npz")
    _, cfg = load_cfg()
    enc, resize = P.encoder_and_resize(cfg, dev)
    arr, t0 = {}, time.time()
    amounts = [x for x in a.amounts.split(",") if (SAND_RAW / f"{x}_test" / "metadata.pt").exists()]
    for x in amounts:
        ds = dataset(f"{x}_test")
        n = min(len(ds), a.eps) if a.eps else len(ds)
        tok = np.lib.format.open_memmap(out.parent / f"tok_{x}.npy", mode="w+", dtype=np.float16, shape=(n, T, 196, 384))
        real = np.zeros((n, T))
        edge = np.zeros((n, T), bool)
        for i in range(n):
            vis = ds.get_frames(i, RAW)[0]["visual"]
            real[i] = count_u8(G, to_u8(vis))
            tok[i] = P.encode(enc, resize, vis, dev, bs=BS_TOK).numpy()
            edge[i] = [E.touches_edge(G.sand_mask(f)) for f in raw512(ds, i)]
            if (i + 1) % 10 == 0:
                print(f"prep {x} {i + 1}/{n} ({time.time() - t0:.0f} s)", flush=True)
        tok.flush()
        arr[f"episodes/{x}"] = np.array(ds.video_names[:n])
        arr[f"px/real/{x}"] = real
        arr[f"edge/{x}"], arr[f"clip/{x}"] = edge, np.zeros((n, T), bool)
    assert "a100" in amounts, "no a100 test split"
    arr["meta"] = np.array(json.dumps({"amounts": amounts, "eps": a.eps, "data": str(SAND_RAW),
                                       "model_frames_raw": [RAW[0], RAW[-1], FS], "utc": utc(), "code_sha256": sha256(__file__)}))
    save_npz(out, arr)
    print(f"wrote {out}", flush=True)
    return 0


def load_prep():
    prep = dict(np.load(RUNS / "prep" / "prep.npz", allow_pickle=False))
    return prep, json.loads(str(prep.pop("meta")))


def cmd_encdec(a):
    import torch
    P, G, E = lab_env()
    import lc6p_decoder as D
    torch.set_num_threads(a.threads)
    dev = torch.device(a.device)
    out = fresh(RUNS / "prep" / "encdec.npz")
    prep, pmeta = load_prep()
    vout = fresh(RUNS / "decoder" / "vdecode.json")
    dec = D.load_decoder(str(DEC), dev)
    stats = {}
    for cell in ("single", "multi"):
        s = np.load(STORE / cell / "token_stats.npz")
        stats[cell] = (torch.as_tensor(s["token_mean"], dtype=torch.float32, device=dev), torch.as_tensor(s["token_std"], dtype=torch.float32, device=dev))
    arr, vd = {}, {}
    for x in pmeta["amounts"]:
        tok = np.load(RUNS / "prep" / f"tok_{x}.npy", mmap_mode="r")
        arr[f"px/encdec/{x}"] = np.stack([count_u8(G, draw(dec, np.array(tok[i]), dev)) for i in range(len(tok))])
        for cell, (mu, sd) in stats.items():
            for i in range(min(2, len(tok))):
                t = torch.from_numpy(np.array(tok[i])).to(dev).float()
                back = ((t - mu) / sd) * sd + mu
                vd.setdefault(x, []).append(bool(np.array_equal(count_u8(G, draw(dec, back.cpu().numpy(), dev)), arr[f"px/encdec/{x}"][i])))
        print(f"encdec {x} {len(tok)}", flush=True)
    vout.write_text(json.dumps({"passed": all(all(v) for v in vd.values()), "per_amount": vd, "episodes_per_amount": 2, "utc": utc()}, indent=1))
    arr["meta"] = np.array(json.dumps({"decoder": {"path": str(DEC), "sha256": sha256(DEC)}, "prep_sha256": sha256(RUNS / "prep" / "prep.npz"), "utc": utc(),
                                       "code_sha256": sha256(__file__)}))
    save_npz(out, arr)
    print(f"wrote {out}", flush=True)
    return 0


def r_token(pm, ym, pm1, ym1):
    """design 23 (2): group means (K, D) of the predicted and real raw tokens of amount a and 1.0 -> (K,)"""
    dy = ym - ym1
    return ((pm - pm1) * dy).sum(1) / (dy * dy).sum(1)


# ------------------------------------------------------------------ rows
class PTC:
    def __init__(self, cell, ckpt, dev):
        import torch
        add_paths()
        import sand_train as ST  # Coder0
        _, _, M = ST.swap(cell)  # before lab_env
        import lc_eval as LE
        self.torch, self.LE, self.dev = torch, LE, dev
        run = TRAIN / f"PTC_sand_{cell}_s0"
        rc = json.load(open(run / "config.json"))
        model = M.build(rc["kind"], rc["arm"], None)
        self.w = run / f"weights_step{PTC_STEPS[ckpt]}.pt"
        model.load_state_dict(torch.load(self.w, map_location="cpu", weights_only=True), strict=True)
        self.model = model.to(dev).eval()
        self.a_mean, self.a_std = rc["action"]["mean"], rc["action"]["std"]
        self.step = PTC_STEPS[ckpt]
        self.train_done = run / "TRAIN_DONE"

    def run(self, tok, raw, mu, sd):
        """tok (b, 55, 196, 384) float16 cache tokens; raw (b, 275, 3) -> raw-space roll and one (b, 51, 196, 384) of frames 4-54 and the real tokens
        standardized (b, 55, 196, 384)"""
        torch, LE = self.torch, self.LE
        b = tok.shape[0]
        Z = ((tok.to(self.dev).float() - mu) / sd).reshape(b, T, -1)
        with torch.no_grad():
            A = self.model.action_encoder(step_actions(raw, self.a_mean, self.a_std).to(self.dev))
            roll = LE.forward("lehami", self.model, Z[:, :C4], A, C4 - 1, T - C4)
            # every one-step window k = 4..54 in the batch dimension: the real k-4..k-1 and the action of step k-1 (forward with s = 0, n = 1)
            zw = torch.stack([Z[:, k - C4:k] for k in range(C4, T)], 1).reshape(b * (T - C4), C4, -1)
            aw = A[:, C4 - 1:T - 1].reshape(b * (T - C4), 1, A.shape[-1])
            one = torch.cat([LE.forward("lehami", self.model, zw[s:s + ONE_CHUNK], aw[s:s + ONE_CHUNK], 0, 1)[:, -1] for s in range(0, len(zw), ONE_CHUNK)])
            one = one.reshape(b, T - C4, -1)
        back = lambda q: q.reshape(b, T - C4, 196, 384) * sd + mu  # noqa: E731
        return back(roll), back(one), Z.reshape(b, T, 196, 384)


class DINOWM:
    def __init__(self, cell, ckpt, dev):
        import torch
        add_paths()
        import sand_train as ST  # Coder0
        run = TRAIN / f"DINOWM_sand_{cell}"
        self.w = run / f"train_sand_sim_h1f5_{cell}_s0_{ckpt.replace('e', 'ep')}.pt"
        self.model, self.a_mean, self.a_std = ST.dino_model(cell, str(self.w), dev)
        self.torch, self.dev = torch, dev
        self.step = int(ckpt[1:])
        self.train_done = run / "TRAIN_DONE"

    def run(self, tok, raw, mu, sd):
        torch, m, dev = self.torch, self.model, self.dev
        b = tok.shape[0]
        z = tok.to(dev).float()
        u = step_actions(raw, self.a_mean, self.a_std).to(dev)
        pro = torch.zeros(b, 1, 1, device=dev)
        with torch.no_grad():
            z_r, _ = m.rollout({"visual": z[:, C4 - 1:C4], "proprio": pro}, u[:, C4 - 1:T - 1])
            roll = z_r["visual"][:, 1:1 + T - C4]
            zw = z[:, C4 - 1:T - 1].reshape(b * (T - C4), 1, 196, 384)
            aw = u[:, C4 - 1:T - 1].reshape(b * (T - C4), 1, u.shape[-1])
            one = torch.cat([m.rollout({"visual": zw[s:s + ONE_CHUNK], "proprio": torch.zeros(len(zw[s:s + ONE_CHUNK]), 1, 1, device=dev)}, aw[s:s + ONE_CHUNK])[0]["visual"][:, 1]
                             for s in range(0, len(zw), ONE_CHUNK)]).reshape(b, T - C4, 196, 384)
        assert roll.shape[1] == one.shape[1] == T - C4
        return roll, one, (z - mu) / sd


def cmd_eval(a):
    import torch
    torch.set_num_threads(a.threads)
    dev = torch.device(a.device)
    kind, cell = a.row.split("_")
    ckpts = PTC_STEPS if kind == "PTC" else DINO_CKPTS
    if a.ckpt not in ckpts:
        raise SystemExit(f"{a.row}: --ckpt is one of {list(ckpts)}")
    row = (PTC if kind == "PTC" else DINOWM)(cell, a.ckpt, dev)  # first: PT-C swaps the lc6p inputs before any lab import
    P, G, E = lab_env()
    out = fresh(RUNS / "eval" / f"{a.row}_{a.ckpt}{'_tok' if a.tokens_only else ''}.npz")
    prep, pmeta = load_prep()
    dec, decoder = None, None
    if not a.tokens_only:
        import lc6p_decoder as D
        ed = dict(np.load(RUNS / "prep" / "encdec.npz", allow_pickle=False))
        emeta = json.loads(str(ed.pop("meta")))
        if sha256(DEC) != emeta["decoder"]["sha256"] or sha256(RUNS / "prep" / "prep.npz") != emeta["prep_sha256"]:
            raise SystemExit("the decoder or the prep is not the one of encdec.npz")
        vd = json.load(open(RUNS / "decoder" / "vdecode.json"))
        info = DEC.parent / "train.json"
        trained = (json.load(open(info)).get("utc") if info.exists() else None) or utc(os.path.getmtime(DEC))
        dec, decoder = D.load_decoder(str(DEC), dev), {**emeta["decoder"], "trained_utc": trained, "vdecode": {"passed": vd["passed"], "utc": vd["utc"]}}
        prep.update(ed)
    st_path = STORE / cell / "token_stats.npz"
    s = np.load(st_path)
    mu = torch.as_tensor(s["token_mean"], dtype=torch.float32, device=dev)
    sd = torch.as_tensor(s["token_std"], dtype=torch.float32, device=dev)
    arr, t0 = dict(prep), time.time()
    means = {}
    for x in sorted(pmeta["amounts"], key=lambda q: q != "a100"):  # the 1.0 group first (design 23)
        ds = dataset(f"{x}_test")
        n = len(prep[f"episodes/{x}"])
        assert list(ds.video_names[:n]) == list(prep[f"episodes/{x}"]), x
        tok = np.load(RUNS / "prep" / f"tok_{x}.npy", mmap_mode="r")
        roll_px, one_px = np.full((n, T), np.nan), np.full((n, T), np.nan)
        z1, cp, tokmse = np.full((n, T), np.nan), np.full((n, T), np.nan), np.full((n, T), np.nan)
        ps, ys = np.zeros((T - C4, 196 * 384)), np.zeros((T - C4, 196 * 384))
        for s0 in range(0, n, a.bs):
            ii = range(s0, min(s0 + a.bs, n))
            b = len(ii)
            tk = torch.from_numpy(np.array(tok[list(ii)]))
            raw = torch.stack([raw_actions(ds, i) for i in ii])
            roll, one, zstd = row.run(tk, raw, mu, sd)
            if dec is not None:
                for j in range(b):
                    roll_px[s0 + j, C4:] = count_u8(G, draw(dec, roll[j].float().cpu().numpy(), dev))
                    one_px[s0 + j, C4:] = count_u8(G, draw(dec, one[j].float().cpu().numpy(), dev))
            y = tk[:, C4:].to(dev).float()
            r = roll.float()
            tokmse[s0:s0 + b, C4:] = ((r - y) ** 2).mean((-2, -1)).double().cpu().numpy()
            ps += r.double().sum(0).reshape(T - C4, -1).cpu().numpy()
            ys += y.double().sum(0).reshape(T - C4, -1).cpu().numpy()
            ostd = (one.float() - mu) / sd
            z1[s0:s0 + b, C4:] = ((ostd - zstd[:, C4:]) ** 2).mean((-2, -1)).double().cpu().numpy()
            cp[s0:s0 + b, 1:] = ((zstd[:, :-1] - zstd[:, 1:]) ** 2).mean((-2, -1)).double().cpu().numpy()
            print(f"{a.row} {a.ckpt} {x} {s0 + b}/{n} ({time.time() - t0:.0f} s)", flush=True)
        arr[f"z1/{x}"], arr[f"z1copy/{x}"], arr[f"tokmse/{x}"] = z1, cp, tokmse
        if dec is not None:
            arr[f"px/roll/{x}"], arr[f"px/one/{x}"] = roll_px, one_px
        means[x] = (ps / n, ys / n)
        if x != "a100":
            rt = np.full(T, np.nan)
            rt[C4:] = r_token(*means[x], *means["a100"])
            arr[f"tokret/{x}"] = rt
    dev_name = torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu"
    arr["meta"] = np.array(json.dumps({"row": a.row, "ckpt": a.ckpt, "step_or_epoch": row.step, "checkpoint": {"path": str(row.w), "sha256": sha256(row.w)},
                                       "decoder": None if decoder is None else {**decoder, "name": "sand measurement decoder", "fallback": False},
                                       "px_unit": "224x224 pixel count",
                                       "ptc_destandardized": kind == "PTC", "reduction_step": a.reduction, "statistics": {"path": str(st_path), "sha256": sha256(st_path)},
                                       "data": pmeta["data"], "device": dev_name, "eval_utc": utc(),
                                       "code_sha256": {"ma_eval.py": sha256(__file__), "sand_train.py": sha256(ST_FILE) if ST_FILE.exists() else None}}))
    save_npz(out, arr)
    status = RUNS / "eval" / f"run_status_{a.row}.json"
    st = json.load(open(status)) if status.exists() else {"row": a.row, "eval_utc": {}}
    st["train_finished_utc"] = utc(os.path.getmtime(row.train_done if row.train_done.exists() else row.w))
    st["eval_utc"][a.ckpt + ("_tok" if a.tokens_only else "")] = utc()
    status.write_text(json.dumps(st, indent=1))
    print(f"wrote {out}", flush=True)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prep")
    p.add_argument("--amounts", default=",".join(AMOUNTS))
    p.add_argument("--eps", type=int, default=0)
    e = sub.add_parser("eval")
    e.add_argument("--row", required=True, choices=ROWS)
    e.add_argument("--ckpt", required=True)
    e.add_argument("--reduction", type=int, default=0, help="the step of the reduction of design 14.2 (0: none)")
    e.add_argument("--bs", type=int, default=4)
    e.add_argument("--tokens_only", action="store_true", help="design 23: no decoder, token quantities only")
    d = sub.add_parser("encdec")
    for q in (p, e, d):
        q.add_argument("--device", default="cuda")
        q.add_argument("--threads", type=int, default=8)
    a = ap.parse_args(argv)
    return {"prep": cmd_prep, "encdec": cmd_encdec, "eval": cmd_eval}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
