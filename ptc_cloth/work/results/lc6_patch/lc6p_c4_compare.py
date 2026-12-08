"""Pair normalized latent MSE from one native and one C4 eval NPZ."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


_PREDICT = range(4, 13)
TRAIN_KEYS = ("action", "batch", "clip", "self_fed", "steps", "ckpt_steps", "lr", "wd",
              "clip_norm", "sched", "precision", "sigreg_weight", "momentum_weight",
              "clips", "train_clips", "val_clips", "starts", "frameskip", "max_clips",
              "stats_sha256", "cache_index_sha256")
_TRAIN_EVIDENCE_KEYS = set(TRAIN_KEYS) | {"action_episode_mapping_sha256"}


def _metadata(archive):
    return json.loads(archive["meta"].item())


def _model_provenance(meta, *, c4):
    keys = ("weights_sha256", "train_config_sha256", "code_sha256")
    if c4:
        keys += ("c4_source", "c4_bank")
    try:
        return {key: meta[key] for key in keys}
    except KeyError as error:
        raise ValueError(f"missing model provenance: {error}") from error



def compare(baseline, candidate):
    """Require identical ordered targets, normalization, control metadata, seed and endpoint."""
    a, c4 = _metadata(baseline), _metadata(candidate)
    if (a.get("c4", False) or c4.get("c4") is not True or
            (a["kind"], a["arm"]) != ("PT", "C") or (c4["kind"], c4["arm"]) != ("PT", "C")):
        raise ValueError("expected a native PT-C baseline and a C4 candidate")
    for key in ("seed", "step", "inputs_sha256"):
        if a[key] != c4[key]:
            raise ValueError(f"mismatched comparison {key}")
    matching = a.get("comparison_training", {})
    if matching.keys() != _TRAIN_EVIDENCE_KEYS or matching != c4.get("comparison_training"):
        raise ValueError("mismatched or incomplete comparison training recipe/action conditioning; replay both modes with the port evaluator")
    provenance = {"A": _model_provenance(a, c4=False), "C4": _model_provenance(c4, c4=True)}
    if a["steps"] != list(_PREDICT) or a["steps"] != c4["steps"]:
        raise ValueError("mismatched evaluation horizons")
    sets = {k.split("/",1)[1] for k in baseline.files if k.startswith("zroll/")}
    if not sets or sets != {k.split("/",1)[1] for k in candidate.files if k.startswith("zroll/")}:
        raise ValueError("same zroll evaluation sets required; replay the native baseline with --latent-mse")
    if not all(a["names_equal"].get(s) and c4["names_equal"].get(s) for s in sets):
        raise ValueError("native ordered evaluation names did not validate")
    summary = {}
    for name in sorted(sets):
        copy_a, copy_c4 = (v[f"z1/copy/{name}"] for v in (baseline, candidate))
        if not np.array_equal(copy_a, copy_c4, equal_nan=True):
            raise ValueError(f"{name}: unequal factual target/copy MSE")
        metric = {}
        for key, label in (("z1", "teacher_mse"), ("zroll", "rollout_mse")):
            x,y = (v[f"{key}/{name}"] for v in (baseline, candidate))
            if (x.ndim != 2 or x.shape != y.shape or x.shape != copy_a.shape
                    or x.shape[-1] != 13 or len(x) == 0):
                raise ValueError(f"{name}: unmatched native metric shapes")
            xa, yc = x[:,4:].astype(np.float64,copy=False), y[:,4:].astype(np.float64,copy=False)
            if not np.isfinite(xa).all() or not np.isfinite(yc).all():
                raise ValueError(f"{name}: nonfinite forecast MSE")
            diff = yc - xa
            metric[label] = {"episodes":len(xa), "A_by_horizon":xa.mean(0).tolist(),
                             "C4_by_horizon":yc.mean(0).tolist(),
                             "paired_C4_minus_A_by_horizon":diff.mean(0).tolist(),
                             "paired_C4_minus_A_by_episode":diff.mean(1).tolist()}
        summary[name] = metric
    return {"seed":a["seed"], "step":a["step"], "forecast_horizons":list(range(1,10)),
            "eval_input_sha256":a["inputs_sha256"], "comparison_training":matching,
            "model_provenance":provenance, "sets":summary}


def _archive_sha(path):
    with path.open("rb") as stream:
        digest = sha256()
        for part in iter(lambda: stream.read(1 << 20), b""):
            digest.update(part)
    return digest.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline",type=Path,required=True)
    p.add_argument("--c4",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args = p.parse_args()
    with np.load(args.baseline,allow_pickle=False) as a, np.load(args.c4,allow_pickle=False) as c4:
        result = compare(a,c4)
    result["evaluation_npz_sha256"] = {"A":_archive_sha(args.baseline), "C4":_archive_sha(args.c4)}
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open("x") as output:
        json.dump(result,output,indent=2,allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
