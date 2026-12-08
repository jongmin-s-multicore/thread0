"""CPU integration on generated native-format tokens; not a cloth experiment.

Run with C4_SMOKE_DINO and C4_SMOKE_LEHAMI pointing at the pinned dependencies.
Weights/checkpoints are generated only in pytest temporary fixtures. The tiny
core uses the actual native model builder with a reduced attention depth/width
for exercising the native optimizer and restart routes, not a replacement model.
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import h5py
import numpy as np
import pytest
import torch


LC6 = Path(__file__).resolve().parents[1]
RESULTS = LC6.parent


def _digest(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(256 * 1024), b""):
            digest.update(chunk)
        return digest.hexdigest()


def _setup(root):
    rng = np.random.default_rng(104)
    for name, target in {
        "results": RESULTS,
        "thread0-clothsize": Path(os.environ["C4_SMOKE_DINO"]).resolve(),
        "lehami": Path(os.environ["C4_SMOKE_LEHAMI"]).resolve(),
    }.items():
        (root / name).symlink_to(target, target_is_directory=True)
    data = root / "data_ssd/cloth_mid4"
    cache = data / "cache"
    cache.mkdir(parents=True)
    count, frames, patches, channels = 6, 65, 196, 384
    episodes = [{"split":"a080_train", "name":f"episode_{i:05d}.mp4", "size":"a080",
                 "offset":i*frames, "n_obs":frames, "a_offset":i*(frames-1), "n_act":frames-1}
                for i in range(count)]
    native_tokens = np.lib.format.open_memmap(cache / "train_tokens.npy", mode="w+", dtype="float16",
                                               shape=(count*frames, patches, channels))
    directions = rng.normal(0, 0.13, (8, patches*channels)).astype("float32")
    for i in range(count):
        coords = rng.normal(0, 0.14, (frames, 8)).astype("float32")
        native_tokens[i*frames:(i+1)*frames] = (coords @ directions).reshape(frames, patches, channels)
    del native_tokens
    actions = rng.normal(0, 0.03, (count, frames, 6)).astype("float32")
    actions[:, -1] = np.nan
    valid = actions[:, :-1].reshape(-1, 6)
    mu, std = valid.mean(0), valid.std(0)
    np.save(cache / "train_actions.npy", (valid-mu)/std)
    (cache / "index.json").write_text(json.dumps({"sets":{"train":{"episodes":episodes}},
                                                 "action_mean":mu.tolist(), "action_std":std.tolist()}))
    (cache / "CACHE_DONE").touch()
    np.savez(data / "token_stats.npz", token_mean=np.linspace(-.025,.025,channels,dtype="float32"),
             token_std=np.linspace(.8,1.2,channels,dtype="float32"))
    with h5py.File(data / "mid4_actions.h5", "w") as f:
        f["action"] = actions.reshape(-1, 6)
        f["ep_offset"] = np.arange(count)*frames
    (data / "mid4_actions.json").write_text(json.dumps({"episodes":episodes}))


def _child(root, mode):
    # LC6 imports are working-layout dependent; each command gets a clean process.
    os.environ.update(LP_ROOT=str(root), LH_ROOT=str(root), DINO_WORK=str(root), DINO_WM_SDPA="0")
    sys.path[:0] = [str(LC6), str(RESULTS / "cloth_mid4")]
    torch.set_num_threads(2)
    import lc6p_c4 as port
    import m4_train
    import m4_train_v2
    assert "--c4" in m4_train_v2.train_argv(0,root/"wrapper",c4=True)

    _, native = m4_train.swap()
    if mode == "architecture":
        original, changed = native.M.build("PT","C",0), port.build(native,0)
        a,b = original.state_dict(),changed.state_dict()
        assert sum(p.numel() for p in changed.parameters()) == 20_080_968
        assert a.keys() == b.keys()
        assert all(torch.equal(v,b[k]) for k,v in a.items())
        return
    native.M.CORE_KW.update(depth=1, heads=2, dim_head=8, mlp_dim=32)
    run = root / ("uninterrupted" if mode == "full" else "resumed")
    args = ["train","--kind","PT","--arm","C","--seed","0","--clip","13","--batch","1", "--steps","3",
            "--ckpt_steps","1,3","--workers","0","--device","cpu","--val_every","0","--val_batches","1",
            "--save_every","1","--log_every","1","--out",str(run)]
    if mode == "wrong_mode":
        try:
            native.main(args + ["--resume"])
        except (SystemExit, ValueError) as error:
            assert "c4" in str(error).lower() or "mode" in str(error).lower(), str(error)
        else:
            raise AssertionError("Euclidean trainer accepted a C4 checkpoint")
        return
    if mode == "wrong_seed":
        args[args.index("--seed") + 1] = "1"
        try:
            native.main(args + ["--c4","--resume"])
        except (SystemExit, ValueError) as error:
            assert "resume" in str(error).lower() or "config" in str(error).lower(), str(error)
        else:
            raise AssertionError("invalid resume seed unexpectedly accepted")
        return
    if mode in ("stop","resume","full"):
        extra = {"stop":["--stop_after","1"], "resume":["--resume"], "full":[]}
        native.main(args+["--c4",*extra[mode]])
        return
    if mode != "eval":
        raise ValueError(mode)
    # Exercise the real evaluator's C4 rollout path, without requiring D0/D1
    # or pretending synthetic input can validate RGB or official cohort NPZs.
    import lc6p_eval as ev
    cfg = json.loads((run / "config.json").read_text())
    historical = {name:value for name,value in cfg.items() if not name.startswith("c4") and name != "train_action_mapping_sha256"}
    historical_run = root / "historical-a"
    historical_run.mkdir()
    with pytest.raises(SystemExit,match="original native mid4_inputs"):
        ev.comparison_recipe(historical_run,historical,cfg["action"])
    receipt = historical_run / "mid4_inputs.json"
    receipt.write_text(json.dumps({"actions_json_sha256":"different-original-episode-mapping"}))
    with pytest.raises(SystemExit,match="recorded training mapping"):
        ev.comparison_recipe(historical_run,historical,cfg["action"])
    receipt.write_text(json.dumps({"actions_json_sha256":cfg["train_action_mapping_sha256"]}))
    assert ev.comparison_recipe(historical_run,historical,cfg["action"]) == ev.comparison_recipe(run,cfg,cfg["action"])

    # Exercise native cache/counts/HDF5 layouts and a 4.2x evaluation set.
    from m4_c4_pilot_data import load as load_pilot
    from lc6p_train import P
    from m4_c4_pilot import FIXED, training_plan
    plan = list(training_plan(native,8,FIXED))
    assert len(plan) == 128
    native_order = list(native.C.StepBatchSampler(range(8),1,0,max_steps=128))
    assert [batch for _,batch,_ in plan] == native_order
    for step,phase_offset,length in ((15,0,16),(16,16,112),(17,16,112),(127,16,112)):
        assert plan[step][2] == native.C.lr_at("step",step-phase_offset,length,native.LR)
    key = "pr420/a420"
    # This basename exists in a080_train; source split defines identity.
    name = "episode_00000.mp4"
    P.EVTOK.mkdir(parents=True)
    P.EVAL_H5.parent.mkdir(parents=True)
    P.COUNTS.parent.mkdir(parents=True)
    eval_tokens = np.lib.format.open_memmap(P.EVTOK / "420.npy",mode="w+",dtype=np.float16,shape=(1,65,196,384))
    eval_tokens[:] = np.arange(65,dtype=np.float16)[None,:,None,None] / 64
    del eval_tokens
    index = P.EVTOK / "index.json"
    index.write_text(json.dumps({"sets":{key:{"names":[name],"file":"420.npy"}}}))
    np.savez(P.COUNTS,**{f"names/{key}":np.array([name])})
    with h5py.File(P.EVAL_H5,"w") as handle:
        group = handle.create_group(key)
        group["names"] = np.array([name.encode()])
        group["action"] = np.arange(390,dtype=np.float32).reshape(65,6) / 390
    cache_index = P.CACHE / "index.json"
    original_index, original_mapping = cache_index.read_text(), P.TRAIN_JSON.read_text()
    indexed = json.loads(original_index)
    episodes = indexed["sets"]["train"]["episodes"]
    for i, other in enumerate(episodes[3:]):
        other.update(split="a060_train",size="a060",name=episodes[i]["name"])
    cache_index.write_text(json.dumps(indexed))
    P.TRAIN_JSON.write_text(json.dumps({"episodes":episodes}))
    pilot_cfg = {"cohort":{"train_splits":["a080_train","a060_train"],"train_per_size":2,"validation_per_size":1,
                           "eval_sets":[key],"eval_per_set":1}}
    train, validation, test, identity = load_pilot(pilot_cfg,root,None)
    assert [r[0] for r in train] == [f"{s}/episode_{i:05d}.mp4" for s in ("a080_train","a060_train") for i in (0,1)]
    assert [r[0] for r in validation] == [f"{s}/episode_00002.mp4" for s in ("a080_train","a060_train")]
    assert test[0][:2] == (f"{P.L.SETS[key][1]}/{name}",key)
    std = native.Standardize("PT","cpu")
    torch.testing.assert_close(test[0][2][:,0], (torch.arange(0,65,5)/64-std.mu[0])/std.sd[0])
    assert identity["kind"] == "native_mid4_cache_subset"
    index.write_text(json.dumps({"sets":{key:{"names":["other.mp4"],"file":"420.npy"}}}))
    with pytest.raises(ValueError,match="order disagree"):
        load_pilot(pilot_cfg,root,None)
    cache_index.write_text(original_index)
    P.TRAIN_JSON.write_text(original_mapping)
    # The next checkpoint restore runs the bank's separate eval-index audit.
    index.unlink()
    ds = native.Clips(cfg["clip"])
    wpath = run / "weights_step3.pt"
    model, bank = ev.restore_model(cfg,wpath,3,dev="cpu")
    saved = torch.load(wpath,map_location="cpu",weights_only=True)
    assert saved["step"] == 3 and saved["c4"] is True
    assert saved["c4_bank"] == cfg["c4_bank"] == bank.identity
    assert saved["c4_source"] == cfg["c4_source"] == port.source_identity()
    plain = root / "bare-weights.pt"
    torch.save(saved["model"],plain)
    with pytest.raises((SystemExit,ValueError),match="[Cc]4|checkpoint|identity"):
        ev.restore_model(cfg,plain,3,dev="cpu")
    one = ds[0]
    q,action = native.prepare({k:v[None] for k,v in one.items()},torch.device("cpu"),native.Standardize("PT","cpu"))
    q = q.flatten(2)
    open_a,teacher_a = ev.run_batch(model,q,action,bank=bank)
    assert open_a.shape == teacher_a.shape == (1,9,196*384)
    assert torch.isfinite(open_a).all() and torch.isfinite(teacher_a).all()
    changed = q.clone()
    changed[:,4:] += .07
    open_b,teacher_b = ev.run_batch(model,changed,action,bank=bank)
    assert torch.equal(open_a,open_b) and torch.equal(teacher_a[:,:1],teacher_b[:,:1])
    assert not torch.equal(teacher_a[:,1:],teacher_b[:,1:])
    action_changed = action.clone()
    action_changed[:,3] += .3
    open_c,_ = ev.run_batch(model,q,action_changed,bank=bank)
    assert not torch.equal(open_a[:,0],open_c[:,0]), "normalized action did not reach C4 dynamics"

    from lehami.derivative import p_causal_last, p_interp_series
    from scene_physics.baselines.ptc_geometry_coupled import rollout
    with torch.no_grad():
        generated = list(rollout(model,bank.chart_at_point,q[:,:4],action[:,3:10],p_causal_last))
        assert len(generated) == 7
        for labels in (q, changed):
            seen = []
            observer = model.action_encoder.register_forward_pre_hook(lambda _, args: seen.append(args[0].clone()))
            try:
                actual = port.loss(native,model,labels,action,bank)
            finally:
                observer.remove()
            assert torch.equal(torch.cat(seen,1),action[:,3:10]), "C4 did not consume exactly the seven native training controls"
            expected_p = p_interp_series(labels,1.)
            expected_q_loss = sum(torch.nn.functional.mse_loss(x,labels[:,h]) for h,(x,_,_) in enumerate(generated,4))/7
            expected_p_loss = sum(torch.nn.functional.mse_loss(p,expected_p[:,h]) for h,(_,p,_) in enumerate(generated,4))/7
            torch.testing.assert_close(actual["pos_loss"],expected_q_loss,rtol=0,atol=0)
            torch.testing.assert_close(actual["mom_loss"],expected_p_loss,rtol=0,atol=0)


@pytest.mark.skipif(not all(os.environ.get(k) for k in ("C4_SMOKE_DINO","C4_SMOKE_LEHAMI")),
                    reason="provide the pinned DINO-WM overlay and LeHami checkout")
def test_native_c4_resume_and_evaluation(tmp_path):
    _setup(tmp_path)
    def run(mode):
        p = subprocess.run([sys.executable,"-B",__file__,str(tmp_path),mode],
                           capture_output=True,text=True,timeout=75)
        assert p.returncode == 0, p.stdout + p.stderr
    run("architecture")
    run("full")
    run("stop")
    run_path = tmp_path/"resumed"
    assert not (run_path/"TRAIN_DONE").exists()
    last = run_path/"last.pt"
    # Native optimizer continuation persists Python and NumPy RNG state. This
    # checkpoint is generated locally above and is not an external artifact.
    assert torch.load(last,weights_only=False,map_location="cpu")["step"] == 1
    before = _digest(last)
    run("wrong_mode")
    run("wrong_seed")
    assert _digest(last) == before
    run("resume")
    assert (run_path/"TRAIN_DONE").exists()
    original = torch.load(tmp_path/"uninterrupted/weights_step3.pt",weights_only=True,map_location="cpu")
    resumed = torch.load(run_path/"weights_step3.pt",weights_only=True,map_location="cpu")
    assert all(torch.equal(x,resumed["model"][k]) for k,x in original["model"].items())
    def trace(p):
        return [(row["step"],row["lr"],row["loss"]) for line in p.read_text().splitlines()
                if (row:=json.loads(line))["kind"]=="train"]
    assert trace(tmp_path/"uninterrupted/log.jsonl") == trace(run_path/"log.jsonl")
    run("eval")


if __name__ == "__main__":
    _child(Path(sys.argv[1]).resolve(),sys.argv[2])
