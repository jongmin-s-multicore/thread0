"""v2 of sand_train_tf.py (Designer 2026-12-09, design 20261209_multi_amount 38.1 "the terms and weights are PT-C's"; Coder0). The one change is V-pair:
momentum_weight is no longer a key that may differ, and its value is checked directly (present in both config.json files and equal).
Every other command (train, bench, info, vtf) is sand_train_tf.py's, imported unchanged; config.json therefore records that file's sha256.
config.json keys that may differ from the paired PT-C: arm, split_arm, row, code_sha256, started_utc, device, host.
usage: as sand_train_tf.py, with this file's name.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sand_train_tf as B  # noqa: E402

PAIR_ALLOWED = B.PAIR_ALLOWED - {"momentum_weight"}
_base_vpair = B.cmd_vpair


def cmd_vpair(a):
    """sand_train_tf.cmd_vpair with PAIR_ALLOWED above, then the direct check of momentum_weight"""
    out = B.fresh(a.out)
    part = B.fresh(str(out) + ".part")
    B.PAIR_ALLOWED = PAIR_ALLOWED
    rc = _base_vpair(type(a)(run=a.run, ref=a.ref, out=str(part)))
    if rc == 2:
        return rc
    rec = json.load(open(part))
    w = [json.load(open(Path(d) / "config.json")).get("momentum_weight") for d in (a.run, a.ref)]
    rec["momentum_weight"] = w
    rec["momentum_weight_equal"] = w[0] is not None and w[0] == w[1]
    rec["passed"] = bool(rec["passed"] and rec["momentum_weight_equal"])
    rec["allowed_keys"] = sorted(PAIR_ALLOWED)
    rec["code_sha256"] = {"sand_train_tf_v2.py": B.SP.sha256(__file__), "sand_train_tf.py": B.SP.sha256(B.__file__)}
    out.write_text(json.dumps(rec, indent=1))
    part.unlink()
    print(f"V-pair (v2): momentum_weight equal {rec['momentum_weight_equal']}; passed {rec['passed']}", flush=True)
    return 0 if rec["passed"] else 3


B.cmd_vpair = cmd_vpair

if __name__ == "__main__":
    sys.exit(B.main())
