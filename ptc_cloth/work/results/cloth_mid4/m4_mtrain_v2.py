"""cloth mid4 follow-up, Part 2, version 2: training of the row M and its checks with proprio_encoder(0) at every step (design
results/lab/design/20261207_cloth_mid4_followup/design.md, 5.1, 8, 13, 14.3 (29cbf6f2); Lab 2026-12-07; Coder). dino_wm env, GPU (CPU for tests).

Version 1 (m4_mtrain.py, SHA256SUMS_m4_m 56556759, not changed) is imported and run with three of its names replaced:
  setup        lc6p_models.build -> MModel for arm M (as before); lh_common.lehami_loss -> m4_mmodel_v2.m_loss for MModel (proprio_encoder(0) at every step)
  code_record  also the sha256 of m4_mmodel_v2.py and of this file (m_inputs.json)
  cmd_vloss    V-loss-M of version 1 and, added by 14.3: on the same weights and batch the proprio input of steps 5-10 is bit equal to proprio_encoder(0)
The commands, arguments and outputs are version 1's (train, bench, info, vway, vform, vloss); vform looks at one steps only and is not touched by 14.3.
usage (cwd thread0-clothsize, env sourced): python results/cloth_mid4/m4_mtrain_v2.py {train --seed S | bench ... | info ... | vway ... | vform ... | vloss ...}
"""
import json
import sys
from pathlib import Path  # noqa: F401  (T.Path in the test)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m4_mtrain as T1  # noqa: E402

MT = T1.MT
VERSION = "v2 (design 14.3: proprio_encoder(0) at every step)"


def setup():
    """m4_train.swap, then lc6p_models.build (arm M) and lh_common.lehami_loss (MModel) pointed at version 2; the other arms keep the passed functions"""
    P, LT = MT.swap()
    import m4_mmodel_v2 as MM
    if getattr(LT.M.build, "m4_patched", False):
        return P, LT, MM
    build0, loss0 = LT.M.build, LT.C.lehami_loss

    def build(kind, arm, seed):
        return MM.build(kind, arm, seed) if arm == MM.ARM else build0(kind, arm, seed)

    def loss(model, *args, **kw):
        return MM.m_loss(model, *args, **kw) if isinstance(model, MM.MModel) else loss0(model, *args, **kw)
    build.m4_patched = True
    LT.M.ARMS = tuple(LT.M.ARMS) + (MM.ARM,)
    LT.M.build, LT.C.lehami_loss = build, loss
    return P, LT, MM


def code_record(MM=None):
    """the same record whichever module (m4_mmodel or m4_mmodel_v2) the caller holds"""
    import m4_mmodel_v2 as M2
    return {"m4_mtrain_v2.py": T1.sha256(__file__), "m4_mmodel_v2.py": T1.sha256(M2.__file__), "m4_mtrain.py": T1.sha256(T1.__file__),
            "m4_mmodel.py": T1.sha256(M2.V1.__file__), "m4_train.py": T1.sha256(MT.__file__), "vit.py": T1.sha256(M2.REPO / "models" / "vit.py"),
            "proprio.py": T1.sha256(M2.REPO / "models" / "proprio.py"), "version": VERSION}


def cmd_vloss(a):
    import torch
    import torch.nn.functional as F
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists: never overwritten")
    _, LT, MM = setup()
    dev = torch.device(a.device)
    ds = LT.Clips(13)
    tr, _ = LT.C.split_clips(len(ds), 0)
    batch = torch.utils.data.default_collate([ds[i] for i in tr[: a.batch]])
    std = LT.Standardize("PT", dev)
    x, act = LT.prepare(batch, dev, std)
    m = MM.MModel(0).to(dev).train()
    o = MM.m_loss(m, None, x, act, diag=True)
    B = x.shape[0]
    with torch.no_grad():
        p0 = m.prop0(B, dev)
        v4, _ = m.step(x[:, 3], m.action_encoder(act[:, 3:4]), p0)
        t4 = F.mse_loss(v4, x[:, 4])
        v5_self, _ = m.step(v4, m.action_encoder(act[:, 4:5]), m.prop0(B, dev))
        v5_real, _ = m.step(x[:, 4], m.action_encoder(act[:, 4:5]), m.prop0(B, dev))
        t5_self, t5_real = F.mse_loss(v5_self, x[:, 5]), F.mse_loss(v5_real, x[:, 5])
        ref = m.prop0(B, dev)
    props = o["prop_inputs"]
    rec = {"check": "V-loss-M (design 8, 14.3)", "version": VERSION, "batch": a.batch, "terms": len(o["terms"]),
           "frame4_bit_equal_teacher_forcing": bool(torch.equal(o["terms"][0].detach(), t4)),
           "frame5_equal_self_fed": bool(torch.equal(o["terms"][1].detach(), t5_self)),
           "frame5_differs_from_real_input": bool(not torch.equal(o["terms"][1].detach(), t5_real)),
           "loss_is_mean_of_terms": bool(torch.equal(o["loss"].detach(), (sum(o["terms"]) / len(o["terms"])).detach())),
           "proprio_inputs_steps_5_10_equal_proprio_encoder_0": [bool(torch.equal(p.detach(), ref)) for p in props[1:]],
           "proprio_inputs_count": len(props)}
    rec["passed"] = all(rec[k] for k in rec if k.startswith(("frame", "loss_is"))) and rec["terms"] == 7 and len(props) == 7 \
        and all(rec["proprio_inputs_steps_5_10_equal_proprio_encoder_0"]) and bool(torch.equal(props[0].detach(), ref))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=1))
    print(f"V-loss-M: passed {rec['passed']}", flush=True)
    return 0 if rec["passed"] else 3


T1.setup, T1.code_record, T1.cmd_vloss = setup, code_record, cmd_vloss


def main(argv=None):
    return T1.main(argv)


if __name__ == "__main__":
    sys.exit(main())
