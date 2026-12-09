"""PushT planning: V-ptc of design 8 (Coder 2026-12-06). dino_wm env, CPU or GPU.

V-ptc: on training clips (pp_train.Items "ptc", drawn with default_rng(0)), the PT-C predictions of the training loss's computation (lh_common.lehami_loss's loop:
  q, p at the anchor frame 3 from sg_momentum of the clip's q, then predictor([q, p], action_encoder(action[:, 3 + k])) for the 7 self-fed steps) are compared with
  the planning path (pp_plan.Models.rollout_from with the clip's cached tokens and proprio embeddings of frames 0-3 and the clip's actions of steps 3..9), before the
  turn back to token values. Passed when the largest relative difference ||plan - loss|| / ||loss|| over clips and steps is <= 1e-4. The weights are a trained
  run's (or seed-0 initial weights with --init, for the code test).
usage: python results/pusht_planning_ptc/pp_check_eval.py vptc --out runs/pusht_planning_ptc/checks/v_ptc.json [--run train_runs/pusht_planning_ptc/PTC_s0]
       [--device cuda] [--clips 8]
"""
import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pp_common as P  # noqa: E402

TOL = 1e-4


def cmd_vptc(a):
    import torch
    import pp_plan as PL
    import pp_train as T
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists: never overwritten")
    dev = torch.device(a.device)
    if a.init:
        run = out.parent / "vptc_init_run"
        run.mkdir(parents=True, exist_ok=True)
        import pp_models as M
        torch.save(M.PTC(0).state_dict(), run / f"weights_step{P.PTC_STEPS}.pt")
    else:
        run = Path(a.run)
    Mo = PL.Models("ptc", run, dev)
    ds = T.Items("ptc", "train", max_traj=200)
    pick = np.random.default_rng(0).choice(len(ds), a.clips, replace=False)
    batch = [ds[int(k)] for k in pick]
    tok = torch.stack([b["tok"] for b in batch]).to(dev)
    prop = torch.stack([b["prop"] for b in batch]).to(dev)
    act = torch.nan_to_num(torch.stack([b["action"] for b in batch]).to(dev), 0.0)
    C = T.C
    worst = 0.0
    with torch.no_grad():
        pe = Mo.pub.proprio_encoder(prop)
        q = Mo.std.q(tok, pe)                                         # (B, 13, 196, 394)
        B = q.shape[0]
        z = q.reshape(B, 13, -1)
        _, p_anchor = C.sg_momentum(z, C.FD_DT, 3)
        qp, pp = z[:, 3].float(), p_anchor
        loss_pred = []
        for k in range(P.CLIP - 6):
            ae = Mo.ptc.action_encoder(act[:, 3 + k: 4 + k])
            o = Mo.ptc.predictor(torch.cat([qp, pp], -1).unsqueeze(1), ae, None).squeeze(1)
            qp, pp = o[..., :z.shape[-1]], o[..., z.shape[-1]:]
            loss_pred.append(qp)
        loss_pred = torch.stack(loss_pred, 1)                         # (B, 7, D)
        rows = []
        for b in range(B):
            zh = {"visual": tok[b:b + 1, :4].float(), "proprio": pe[b:b + 1, :4]}
            out_ = Mo.rollout_from(zh, None, act[b:b + 1, 3: 3 + P.CLIP - 6])
            plan_q = Mo.std.q(out_["visual"], torch.zeros_like(out_["proprio"]))[..., :P.VIS]     # the visual part, standardized again
            ref = loss_pred[b].reshape(P.CLIP - 6, P.N_PATCH, P.QDIM)[..., :P.VIS]
            r = float((torch.linalg.vector_norm((plan_q[0] - ref).flatten(1), dim=1) / torch.linalg.vector_norm(ref.flatten(1), dim=1)).max())
            pr = out_["proprio"][0]
            pref = (loss_pred[b].reshape(P.CLIP - 6, P.N_PATCH, P.QDIM)[..., P.VIS:] * Mo.std.psd + Mo.std.pmu).mean(1)
            rp = float((torch.linalg.vector_norm(pr - pref, dim=1) / torch.linalg.vector_norm(pref, dim=1)).max())
            rows.append({"clip": [int(x) for x in ds.items[int(pick[b])]], "visual_rel_max": r, "proprio_rel_max": rp})
            worst = max(worst, r, rp)
    rec = {"check": "V-ptc", "clips": len(rows), "rows": rows, "max_rel": worst, "tol": TOL, "passed": bool(worst <= TOL), "run": str(run), "init_weights": a.init,
           "device": P.device_record(a.device), "code_sha256": {f: P.sha256(HERE / f) for f in ("pp_check_eval.py", "pp_plan.py", "pp_train.py")}}
    P.write_json(out, rec)
    print(f"V-ptc: {len(rows)} clips, largest relative difference {worst:.2e}, passed {rec['passed']}", flush=True)
    return 0 if rec["passed"] else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("vptc")
    v.add_argument("--out", required=True)
    v.add_argument("--run", default=str(P.TRAIN / "PTC_s0"))
    v.add_argument("--device", default="cuda")
    v.add_argument("--clips", type=int, default=8)
    v.add_argument("--init", action="store_true", help="tests: seed-0 initial weights instead of a run")
    a = ap.parse_args(argv)
    return cmd_vptc(a)


if __name__ == "__main__":
    sys.exit(main())
