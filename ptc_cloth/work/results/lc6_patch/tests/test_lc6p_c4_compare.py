import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest


spec = importlib.util.spec_from_file_location("lc6p_c4_compare",Path(__file__).resolve().parents[1]/"lc6p_c4_compare.py")
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)


def _result(path,c4,*,order="x",swap_copy=False, batch=8, shift_action=False):
    set_name = "nine/a080"
    recipe = dict.fromkeys(report.TRAIN_KEYS, "fixed")
    recipe.update(batch=batch,action={"mean":[0.2 if shift_action else 0.1],"std":[1.]},
                  action_episode_mapping_sha256="episode-mapping")
    meta = dict(c4=c4,kind="PT",arm="C",seed=0,step=61170,steps=list(range(4,13)),
                inputs_sha256={"counts":order},names_equal={set_name:True},comparison_training=recipe,
                weights_sha256="C4-weight" if c4 else "A-weight",train_config_sha256="config",code_sha256={"eval":"source"})
    if c4:
        meta.update(c4_source="geometry",c4_bank={"sha256":"bank"})
    z = np.concatenate((np.full((2,4),np.nan),1.+np.arange(18.).reshape(2,9)),axis=1)
    np.savez(path,meta=json.dumps(meta),**{f"z1/{set_name}":z-(c4*.125), f"zroll/{set_name}":z-(c4*.5),
                                         f"z1/copy/{set_name}":z+(10 if swap_copy else 0)})


def test_match_keeps_teacher_and_open_loop_errors_separate(tmp_path):
    a,c4 = tmp_path/"a.npz",tmp_path/"c4.npz"
    _result(a,False)
    _result(c4,True)
    with np.load(a,allow_pickle=False) as base,np.load(c4,allow_pickle=False) as port:
        comparison = report.compare(base,port)
        observed = comparison["sets"]["nine/a080"]
    assert observed["teacher_mse"]["paired_C4_minus_A_by_horizon"] == [-.125]*9
    assert observed["rollout_mse"]["paired_C4_minus_A_by_episode"] == [-.5]*2
    assert comparison["model_provenance"]["C4"]["c4_bank"]["sha256"] == "bank"
    assert comparison["model_provenance"]["A"]["weights_sha256"] == "A-weight"


@pytest.mark.parametrize(("order","swap_copy","reason"),[("altered",False,"inputs_sha256"),("x",True,"target")])
def test_mismatched_order_or_targets_are_not_compared(tmp_path,order,swap_copy,reason):
    a,c4 = tmp_path/"a.npz",tmp_path/"c4.npz"
    _result(a,False)
    _result(c4,True,order=order,swap_copy=swap_copy)
    with np.load(a,allow_pickle=False) as base,np.load(c4,allow_pickle=False) as port:
        with pytest.raises(ValueError,match=reason):
            report.compare(base,port)


@pytest.mark.parametrize("change",[{"batch":4},{"shift_action":True}])
def test_rejects_unmatched_budget_or_action_normalization(tmp_path,change):
    a,c4 = tmp_path/"a.npz",tmp_path/"c4.npz"
    _result(a,False)
    _result(c4,True,**change)
    with np.load(a,allow_pickle=False) as base,np.load(c4,allow_pickle=False) as port:
        with pytest.raises(ValueError,match="training recipe/action conditioning"):
            report.compare(base,port)
