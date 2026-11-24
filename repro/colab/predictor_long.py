"""ACWM-Phys world model 의 predictor 만 이어서 오래 학습한다 (큰 GPU 한 장, 예: Colab G4 = RTX PRO 6000 96 GB).

인코더(DINOv2)는 동결이고 디코더는 predictor 와 따로 학습되므로(정답 프레임의 잠재만 재구성), predictor 의 학습에는
"프레임의 DINOv2 패치 토큰"과 action 만 있으면 된다. 그래서
  1) 학습·검증 에피소드의 모든 프레임을 한 번 인코딩해 토큰을 GPU 메모리에 올려 두고 (float16, 환경당 12-20 GB),
  2) train.py 와 같은 모델(VWorldModel, 디코더 없이)·같은 손실·같은 옵티마이저 설정·같은 배치 크기로 predictor 를 이어 학습한다.
영상 디코딩, 인코더 forward, 디코더 forward/backward 가 스텝에서 빠져 train.py 보다 훨씬 빠르다.
시작할 때 불러온 가중치의 검증 손실을 다시 재서 원래 학습 로그의 값과 비교한다 (경로가 같은지 확인).

입력은 ckpt_tools.py slim 이 만든 파일, 출력은 --epochs 의 각 epoch 에서의 가중치(<out>/<model>_ep<N>.pt)와 로그(<out>/<model>.jsonl).
레포의 고정 환경이 아니어도 돈다: torch, torchvision, einops, omegaconf, hydra-core, decord 만 쓴다 (plan.py·train.py 를 import 하지 않는다).

다른 split 의 에피소드를 학습에 섞을 수도 있다 (예: OoD 테스트 에피소드의 일부). --extra_split ood_test --extra_train smaller:even,larger:even
이면 파일 이름이 smaller_*, larger_* 인 에피소드 중 번호가 짝수인 것을 학습에 넣고 나머지는 검증 세트 ood_smaller, ood_larger 로 따로 잰다
(규칙: all, none, even, odd, mod<M>=<r>.<r>... 는 번호를 M 으로 나눈 나머지가 r 중 하나인 것. 예: mod4=0.1). --from_scratch 는 불러온 가중치를 쓰지 않고 epoch 0 부터 새로 학습한다 (설정·분할·action 통계만 slim 에서 가져온다).

데이터는 slim 설정의 env.dataset (hydra target) 그대로 만든다: Cloth Move·Push Sand·Stack Cube 와 새 환경은 acwm_phys_dset,
Pour Water 는 acwm_pour_water_dset. data_path 에서 "acwm_phys/" 뒤의 부분만 남기고 <ACWM-Phys root> 아래로 옮긴다.
cloth_sim (PyFleX Cloth Move, data_path 에 "acwm_phys/" 가 없다) 은 <root>/cloth_sim 을 읽는다.

cloth_sim 의 크기 split 처럼 extra split 을 여러 개 줄 수 있다: --extra_split a026_train,a248_train --extra_train all:even 이면 규칙을
split 마다 적용한다 (파일 이름에 접두사가 없어서 group 은 all). --held_out_max N 은 학습에 넣지 않은 extra episode 중 검증 세트로 잴
episode 수를 group 마다 N 개로 줄인다 (0 이면 재지 않는다). --val_splits a026_test,a040_test --val_max 20 은 다른 split 의 앞 20 episode 를
검증 세트로 잰다 (log 의 val_<split>_z_visual_loss, 학습에 쓰지 않는다).
--base_train 규칙 은 base split (slim 의 train_names, cloth_sim 에서는 ind_train 의 학습 1,800 episode) 가운데 학습에 넣을 episode 를 고른다. 규칙은
--extra_train 과 같다 (all, none, even, odd, mod<M>=<r>.<r>... 는 번호 기준). 기본값 all 은 지금 동작이다. none 이면 base split 의 episode 가 학습에 들어가지 않고
(예: --extra_split a060_train,a080_train,a125_train,a160_train 만으로 학습), 검증 세트 valid (slim 의 val_names)와 action 통계는 base split 의 것을 그대로 쓴다.
규칙을 쓰면 <name>_split.json 에 base split 의 학습 목록과 split 마다 학습 episode 수, mod 규칙의 번호 나머지 집합 (summary) 이 남는다.
--list_only 는 이 목록을 쓰고 token 을 만들기 전에 끝낸다 (학습 목록 확인용).
--ref_epoch_steps S 는 epoch 하나를 optimizer step S 개로 센다 (예: 4125 = ind_train 1,800 episode 의 한 epoch). 학습 세트가 커도
--epochs 15 가 같은 step 수 (15 x S) 가 되어 학습량을 맞출 수 있다. batch 는 데이터 permutation 을 끊김 없이 이어서 뽑는다.
--bench N 은 학습 전에 속도를 잰다: (1) 실제 학습 step/s, (2) GPU 에 있는 batch 하나로 반복 학습한 step/s, (3) token cache 에서
batch 만 만드는 batch/s. 잰 뒤 seed 를 다시 정하므로 학습 결과는 --bench 가 없을 때와 같다.
model 의 초기 가중치는 --seed 로만 정해진다 (만들기 직전에 seed 를 다시 정한다). 같은 seed 면 학습 데이터가 달라도 같은 가중치에서 시작한다.

이어 학습: --init <가중치.pt> 는 이 파일(이 스크립트가 낸 <model>_ep<N>.pt)의 predictor·action·proprio 가중치와 epoch 에서
시작한다 (그 파일에 옵티마이저 상태는 없어서 AdamW 는 새로 시작한다). --state_every N 은 N epoch 마다 옵티마이저까지 담은
<out>/<name>_state.pt 를 쓰고, --resume 은 그 파일이 있으면 거기서 이어 간다 (세션이 끊긴 뒤). 검증할 때마다 검증 손실이
가장 낮은 가중치를 <out>/<name>_best.pt 로 둔다.

usage (cwd = repo root):
  python repro/colab/predictor_long.py <slim.pt> <ACWM-Phys root> <out dir> --epochs 30,60,120,240
         [--device cuda] [--max_episodes 0] [--batch_size 0] [--seed 0] [--tf32] [--amp] [--compile]
         [--extra_split ood_test --extra_train smaller:even,larger:even] [--from_scratch] [--eval_only] [--tag NAME] [--tokens_cpu]
         [--init weights.pt] [--state_every 5] [--resume] [--val_every 5]
         [--held_out_max -1] [--val_splits a026_test,... --val_max 20] [--ref_epoch_steps 0] [--bench 0] [--base_train all] [--list_only]
"""
import os, re, sys, json, time, argparse, itertools
import torch
import torch.nn as nn
import hydra
from omegaconf import OmegaConf
from torchvision import transforms

sys.path.insert(0, os.getcwd())
from datasets.acwm_phys_dset import ACWMPhysDataset
from datasets.acwm_pour_water_dset import ACWMPourWaterDataset
from datasets.traj_dset import split_traj_datasets
from models.visual_world_model import VWorldModel

SUBDIR = {"acwm_cloth_move": "deformable/clothmove", "acwm_push_sand": "particle/push_sand", "acwm_stack_cube": "rigid_dynamics/stack_cube",
          "acwm_pour_water": "particle/pour_water"}


class CachedTokens(nn.Module):
    """Stands in for the frozen encoder: the "images" it receives are already its patch tokens."""
    name = "cached_tokens"
    latent_ndim = 2

    def __init__(self, emb_dim, patch_size):
        super().__init__()
        self.emb_dim, self.patch_size = emb_dim, patch_size

    def forward(self, x):
        return x


class Frames(torch.utils.data.Dataset):
    """eps: list of (dataset, episode index)"""
    def __init__(self, eps):
        self.eps = eps

    def __len__(self):
        return len(self.eps)

    def __getitem__(self, k):
        d, i = self.eps[k]
        return k, d.get_frames(i, range(n_obs_of(d, i)))[0]["visual"]


@torch.no_grad()
def encode_all(eps, encoder, resize, dev, workers, tdev):
    """-> tokens (n_frames_total, patches, dim) float16 on tdev, first-frame offset of every episode"""
    n_obs = [n_obs_of(d, i) for d, i in eps]
    offs = torch.tensor([0] + list(itertools.accumulate(n_obs))[:-1])
    probe = encoder(resize(torch.zeros(1, 3, 224, 224, device=dev)))
    tok = torch.empty(sum(n_obs), probe.shape[1], probe.shape[2], dtype=torch.float16, device=tdev)
    loader = torch.utils.data.DataLoader(Frames(eps), batch_size=None, shuffle=False, num_workers=workers)
    t0 = time.time()
    for n, (k, vis) in enumerate(loader):
        vis = vis.to(dev)
        tok[offs[k] : offs[k] + len(vis)] = torch.cat([encoder(resize(vis[s : s + 256])) for s in range(0, len(vis), 256)]).half().to(tdev)
        if n % 200 == 0:
            print(f"  encoded {n}/{len(eps)} episodes {time.time() - t0:.0f}s", flush=True)
    return tok, offs


def slices(eps, offs, a_offs, f, num_frames):
    """every training window of train.py's slicer: frame indices (n, num_frames) and action indices (n, num_frames * f), global"""
    fr, ac = [], []
    for k, (d, i) in enumerate(eps):
        T = int(d.seq_lengths[i])
        starts = torch.arange(max(T - num_frames * f + 1, 0))
        fr.append(offs[k] + starts[:, None] + f * torch.arange(num_frames)[None])
        ac.append(a_offs[k] + starts[:, None] + torch.arange(num_frames * f)[None])
    return torch.cat(fr), torch.cat(ac)


def pick(names, rules):
    """names of the extra split -> (indices for training, {group: held-out indices}); group = file-name prefix before '_episode'"""
    import re
    train, held = [], {}
    for i, n in enumerate(names):
        g = n.split("_episode")[0] if "_episode" in n and not n.startswith("episode") else "all"
        num = int(re.search(r"(\d+)", n.split("episode")[-1]).group(1))
        rule = rules.get(g, "none")
        use = rule == "all" or (rule == "even" and num % 2 == 0) or (rule == "odd" and num % 2 == 1)
        if rule.startswith("mod"):  # e.g. mod4=0.1: number % 4 in {0, 1}
            m, rs = rule[3:].split("=")
            use = num % int(m) in {int(r) for r in rs.split(".")}
        if use:
            train.append(i)
        else:
            held.setdefault(g, []).append(i)
    return train, held


class Same(dict):
    """a rules dict for pick() that gives one rule to every group (pick reads rules.get(group, "none"))"""

    def __init__(self, rule):
        super().__init__()
        self.rule = rule

    def get(self, key, default=None):
        return self.rule


def check_rule(rule):
    """the rule of --base_train: all, none, even, odd or mod<M>=<r>.<r>... (pick would read an unknown rule as none: a typo must not drop the episodes silently)"""
    if not (rule in ("all", "none", "even", "odd") or re.fullmatch(r"mod[1-9]\d*=\d+(\.\d+)*", rule)):
        raise SystemExit(f"--base_train: unknown rule {rule!r} (all, none, even, odd or mod<M>=<r>.<r>...)")
    return rule


def pick_base(names, rule):
    """names of the base split's training episodes -> indices into names of those that join the training under `rule` (the rules of pick, for every name)"""
    return pick(names, Same(rule))[0]


def episode_number(name):
    return int(re.search(r"(\d+)", name.split("episode")[-1]).group(1))  # as pick()


def split_summary(base_rec, record, rules):
    """summary of <name>_split.json when --base_train is used: training episodes per split and, for the rule mod<M>=... of --extra_train (group all), the set of
    remainders of their numbers modulo M. base_rec: the base split's record, record: {extra split: {"train": names, ...}}, rules: {group: rule}"""
    per = {base_rec["split"]: len(base_rec["train"])}
    per.update({xs: len(r["train"]) for xs, r in record.items()})
    rule, rem = rules.get("all", ""), {}
    if rule.startswith("mod"):
        m = int(rule[3:].split("=")[0])
        rem = {xs: {"modulus": m, "remainders": sorted({episode_number(n) % m for n in r["train"]})} for xs, r in record.items()}
    return {"train_episodes": sum(per.values()), "per_split": per, "remainders": rem}


def remap(path, data_root):
    """<anything>/acwm_phys/<env folder> -> <data_root>/<env folder>; a path without acwm_phys/ (cloth_sim) -> <data_root>/<last folder>"""
    path = str(path).rstrip("/")
    tail = path.split("acwm_phys/", 1)[-1] if "acwm_phys/" in path else os.path.basename(path)
    return os.path.join(data_root, tail)


def n_obs_of(d, i):
    return d.n_obs[i] if hasattr(d, "n_obs") else int(d.seq_lengths[i])  # Pour Water: frames = actions


def save_atomic(obj, path):
    torch.save(obj, path + ".tmp")
    os.replace(path + ".tmp", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("slim"); ap.add_argument("data_root"); ap.add_argument("out")
    ap.add_argument("--epochs", default="30,60,120,240")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max_episodes", type=int, default=0)
    ap.add_argument("--batch_size", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tf32", action="store_true", help="TF32 matmul (faster on recent GPUs; float32 weights, about 1e-3 relative matmul error)")
    ap.add_argument("--amp", action="store_true", help="bfloat16 autocast for the predictor forward (the loss is still computed in float32)")
    ap.add_argument("--compile", action="store_true", help="torch.compile the predictor (same math, less per-step overhead)")
    ap.add_argument("--extra_split", default="", help="another split of the same environment whose episodes can join the training set")
    ap.add_argument("--extra_train", default="", help="group:rule[,group:rule] with rule all|none|even|odd|mod<M>=<r>.<r>; the other episodes become validation sets ood_<group>")
    ap.add_argument("--from_scratch", action="store_true")
    ap.add_argument("--eval_only", action="store_true", help="only measure the loaded weights on the validation sets (the training set is not encoded)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--tokens_cpu", action="store_true", help="keep the cached tokens in RAM instead of on the GPU (when the GPU is shared; a little slower)")
    ap.add_argument("--init", default="", help="start from these weights (<model>_ep<N>.pt of an earlier run) instead of the slim's")
    ap.add_argument("--state_every", type=int, default=5, help="write <name>_state.pt (weights + optimizers) every N epochs")
    ap.add_argument("--resume", action="store_true", help="continue from <out>/<name>_state.pt if it exists")
    ap.add_argument("--val_every", type=int, default=5)
    ap.add_argument("--held_out_max", type=int, default=-1, help="extra episodes not used for training that are measured as validation sets, per group (-1: all)")
    ap.add_argument("--val_splits", default="", help="splits whose first --val_max episodes are measured as validation sets val_<split>")
    ap.add_argument("--val_max", type=int, default=20)
    ap.add_argument("--ref_epoch_steps", type=int, default=0, help="optimizer steps per epoch (0: one pass over the training slices)")
    ap.add_argument("--bench", type=int, default=0, help="measure the speeds with this many steps before training")
    ap.add_argument("--base_train", default="all", help="rule (all|none|even|odd|mod<M>=<r>.<r>, by episode number) for the training episodes of the base split that join the training; "
                    "its validation episodes and the action statistics stay (default all: as before)")
    ap.add_argument("--list_only", action="store_true", help="write <name>_split.json and stop before the tokens are encoded")
    args = ap.parse_args()
    dev = args.device
    S = torch.load(args.slim, map_location="cpu")
    cfg = OmegaConf.create(S["cfg"])
    name, env, H, P, f = S["model_name"] + (f"_{args.tag}" if args.tag else ""), cfg.env.name, cfg.num_hist, cfg.num_pred, cfg.frameskip
    init = torch.load(args.init, map_location="cpu") if args.init else None
    start_epoch = 0 if args.from_scratch else (int(init["epoch"]) if init else S["epoch"])
    B = args.batch_size or cfg.training.batch_size
    milestones = sorted(int(e) for e in args.epochs.split(","))
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)
    if args.tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    amp = lambda: torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.amp and dev.startswith("cuda"))
    tdev = "cpu" if args.tokens_cpu else dev  # where the cached tokens and their slice indices live

    # ---- data: same episodes, split and action normalization as the original run (the env's own dataset target)
    ds = OmegaConf.create(OmegaConf.to_container(cfg.env.dataset))
    ds.data_path = remap(ds.data_path, args.data_root)
    _, trajs = hydra.utils.call(ds, num_hist=H, num_pred=P, frameskip=f)
    dset = trajs["train"].dataset
    tf = hydra.utils.instantiate(ds.transform)
    if env == "acwm_pour_water":  # its own loader (action dims 1 and 3)
        def make(split, **kw):
            return ACWMPourWaterDataset(ds.data_path, split, transform=tf, normalize_action=cfg.normalize_action, **kw)
    else:
        def make(split, **kw):
            return ACWMPhysDataset(ds.data_path, split, transform=tf, normalize_action=cfg.normalize_action,
                                   action_dims=None if ds.action_dims is None else list(ds.action_dims), action_format=ds.action_format, **kw)
    assert torch.allclose(dset.action_mean, S["action_mean"]) and torch.allclose(dset.action_std, S["action_std"]), "action statistics differ"
    by_name = {n: i for i, n in enumerate(dset.video_names)}
    tr_idx, va_idx = [by_name[n] for n in S["train_names"]], [by_name[n] for n in S["val_names"]]
    print("split identical to torch's own on this machine:", list(trajs["train"].indices) == tr_idx, flush=True)
    n_base = len(tr_idx)
    if args.base_train != "all":  # which of the base split's training episodes join the training; its validation set and the action statistics stay
        tr_idx = [tr_idx[k] for k in pick_base([dset.video_names[i] for i in tr_idx], check_rule(args.base_train))]
    if args.max_episodes:
        tr_idx, va_idx = tr_idx[: args.max_episodes], va_idx[: max(args.max_episodes // 4, 2)]
    base_rec = None
    if args.base_train != "all":
        base_rec = {"split": getattr(getattr(dset, "split_path", None), "name", "base"), "rule": args.base_train, "n_train_before": n_base,
                    "train": [dset.video_names[i] for i in tr_idx]}
        print(f"base split {base_rec['split']}: {len(tr_idx)} of {n_base} training episodes into training (--base_train {args.base_train}); "
              f"{len(va_idx)} validation episodes and the action statistics kept", flush=True)
    sets = {"train": [(dset, i) for i in tr_idx], "valid": [(dset, i) for i in va_idx]}
    record = {}
    for xs in [s for s in args.extra_split.split(",") if s]:  # same action normalization as the training data
        extra = make(xs, action_stats=(dset.action_mean, dset.action_std))
        ex_train, ex_held = pick(extra.video_names, dict(r.split(":") for r in args.extra_train.split(",") if r))
        if args.max_episodes:
            ex_train, ex_held = ex_train[:4], {g: v[:4] for g, v in ex_held.items()}
        if args.held_out_max >= 0:
            ex_held = {g: v[: args.held_out_max] for g, v in ex_held.items() if args.held_out_max > 0}
        sets["train"] += [(extra, i) for i in ex_train]
        for g, v in ex_held.items():
            sets[f"ood_{g}" if g != "all" else f"ood_{xs}"] = [(extra, i) for i in v]
        record[xs] = {"train": [extra.video_names[i] for i in ex_train], "held_out": {g: [extra.video_names[i] for i in v] for g, v in ex_held.items()}}
        print(f"extra split {xs}: {len(ex_train)} episodes into training, held out " + ", ".join(f"{g} {len(v)}" for g, v in ex_held.items()), flush=True)
    assert sets["train"], "no training episodes: --base_train leaves none of the base split and no --extra_split adds any"
    if record or base_rec:
        one = record[next(iter(record))] if len(record) == 1 else None  # one extra split: the old file layout
        body = {"extra_split": args.extra_split, **(one if one else {"splits": record})}
        if base_rec:  # only with --base_train: the base split's list, the counts per split and the remainders (the training list that the Engineer checks)
            body.update({"base_train": base_rec, "summary": split_summary(base_rec, record, dict(r.split(":") for r in args.extra_train.split(",") if r))})
        json.dump(body, open(os.path.join(args.out, f"{name}_split.json"), "w"), indent=1)
    if args.list_only:
        print(f"list only: {len(sets['train'])} training episodes, listed in {os.path.join(args.out, name + '_split.json')}", flush=True)
        return
    for vs in [s for s in args.val_splits.split(",") if s]:
        v = make(vs, action_stats=(dset.action_mean, dset.action_std))
        sets[vs] = [(v, i) for i in range(min(args.val_max, len(v.video_names)) if not args.max_episodes else 2)]

    # ---- tokens of every frame, on the GPU
    if args.eval_only:
        sets.pop("train")
    encoder = hydra.utils.instantiate(cfg.encoder).to(dev).eval()
    enc_size = cfg.img_size // 16 * encoder.patch_size  # VWorldModel: decoder_scale 16
    resize = transforms.Resize(enc_size)
    t0 = time.time()
    data = {}
    for split, eps in sets.items():
        tok, offs = encode_all(eps, encoder, resize, dev, args.workers, tdev)
        acts = [d.actions[i] for d, i in eps]
        a_offs = torch.tensor([0] + list(itertools.accumulate(len(a) for a in acts))[:-1])
        fr, ac = slices(eps, offs, a_offs, f, H + P)
        data[split] = (tok, torch.cat(acts).to(dev), fr.to(tdev), ac.to(dev))
        print(f"{split}: {len(eps)} episodes, {len(tok)} frames, {len(fr)} slices, tokens {tok.numel() * 2 / 2**30:.1f} GB", flush=True)
    emb_dim, patch_size = encoder.emb_dim, encoder.patch_size
    del encoder
    torch.cuda.empty_cache() if dev.startswith("cuda") else None
    print(f"encoding took {time.time() - t0:.0f}s", flush=True)

    # ---- model: train.py's, without encoder and decoder
    if not dev.startswith("cuda"):  # models/vit.py puts its attention mask on 'cuda' in the constructor; keep it where it is for a CPU test
        import models.vit as vit

        class _Stay(torch.Tensor):
            def to(self, *a, **k):
                return self.as_subclass(torch.Tensor)

        _gen = vit.generate_mask_matrix
        vit.generate_mask_matrix = lambda npatch, nwindow: _gen(npatch, nwindow).as_subclass(_Stay)
    A = dset.action_dim * f

    def build():
        proprio_encoder = hydra.utils.instantiate(cfg.proprio_encoder, in_chans=1, emb_dim=cfg.proprio_emb_dim)
        action_encoder = hydra.utils.instantiate(cfg.action_encoder, in_chans=A, emb_dim=cfg.action_emb_dim)
        n_patches = (cfg.img_size // 16) ** 2
        predictor = hydra.utils.instantiate(cfg.predictor, num_patches=n_patches, num_frames=H,
                                            dim=emb_dim + (cfg.proprio_emb_dim * cfg.num_proprio_repeat + cfg.action_emb_dim * cfg.num_action_repeat) * cfg.concat_dim)
        model = VWorldModel(image_size=cfg.img_size, num_hist=H, num_pred=P, encoder=CachedTokens(emb_dim, patch_size), proprio_encoder=proprio_encoder,
                            action_encoder=action_encoder, decoder=None, predictor=predictor, proprio_dim=cfg.proprio_emb_dim, action_dim=cfg.action_emb_dim,
                            concat_dim=cfg.concat_dim, num_action_repeat=cfg.num_action_repeat, num_proprio_repeat=cfg.num_proprio_repeat,
                            train_encoder=False, train_predictor=True, train_decoder=False).to(dev)
        opt_p = torch.optim.AdamW(predictor.parameters(), lr=cfg.training.predictor_lr)
        opt_a = torch.optim.AdamW(itertools.chain(action_encoder.parameters(), proprio_encoder.parameters()), lr=cfg.training.action_encoder_lr)  # its state is not in the checkpoint
        return model, predictor, action_encoder, proprio_encoder, opt_p, opt_a

    def batch(split, idx):
        tok, acts, fr, ac = data[split]
        obs = {"visual": tok[fr[idx]].to(dev).float(), "proprio": torch.zeros(len(idx), H + P, 1, device=dev)}
        return obs, acts[ac[idx.to(dev)]].reshape(len(idx), H + P, A)

    if args.bench and not args.eval_only:  # three speeds (AGENTS.md 3.4) on a throwaway model; the seed is set again below
        m, _, _, _, op, oa = build()
        n_b = len(data["train"][2])

        def train_step(o, a):
            with amp():
                _, _, _, loss, _ = m(o, a)
            op.zero_grad(set_to_none=True); oa.zero_grad(set_to_none=True)
            loss.backward()
            op.step(); oa.step()

        def timed(fn, n):
            fn(0)
            torch.cuda.synchronize() if dev.startswith("cuda") else None
            t = time.time()
            for k in range(n):
                fn(k)
            torch.cuda.synchronize() if dev.startswith("cuda") else None
            return n / (time.time() - t)
        idxs = [torch.randint(n_b, (B,), device=tdev) for _ in range(args.bench + 1)]
        fixed = batch("train", idxs[0])
        sp = {"real_step_per_s": timed(lambda k: train_step(*batch("train", idxs[k])), args.bench),
              "gpu_batch_step_per_s": timed(lambda k: train_step(*fixed), args.bench),
              "batch_only_per_s": timed(lambda k: batch("train", idxs[k]), args.bench)}
        print(json.dumps({"bench_steps": args.bench, **{k: round(v, 2) for k, v in sp.items()}}), flush=True)
        del m, op, oa, fixed
        torch.cuda.empty_cache() if dev.startswith("cuda") else None

    torch.manual_seed(args.seed)  # the initial weights depend only on the seed (not on how many splits were encoded)
    model, predictor, action_encoder, proprio_encoder, opt_p, opt_a = build()
    W = init if init else S
    if not args.from_scratch:
        predictor.load_state_dict(W["predictor"]); action_encoder.load_state_dict(W["action_encoder"]); proprio_encoder.load_state_dict(W["proprio_encoder"])
    if args.compile:
        model.predictor = torch.compile(predictor)  # shares the parameters; state dicts are taken from `predictor`
    if not args.from_scratch and not init and S.get("predictor_optimizer") is not None:
        opt_p.load_state_dict(S["predictor_optimizer"])  # with --init the optimizer starts fresh (weights files have no optimizer state)

    @torch.no_grad()
    def evaluate(split, cap=None):
        model.eval()
        n = len(data[split][2]) if cap is None else min(cap, len(data[split][2]))
        tot = {"z_visual_loss": 0.0, "z_loss": 0.0}
        for s in range(0, n, 256):
            idx = torch.arange(s, min(s + 256, n), device=tdev)
            with amp():
                _, _, _, _, comp = model(*batch(split, idx))
            for k in tot:
                tot[k] += comp[k].item() * len(idx)
        return {k: v / n for k, v in tot.items()}

    log = open(os.path.join(args.out, f"{name}.jsonl"), "a")
    def emit(rec):
        log.write(json.dumps(rec) + "\n"); log.flush()
        print(json.dumps(rec), flush=True)

    def evaluate_all():
        """InD validation loss, and the same loss on every held-out group of the extra split"""
        v = evaluate("valid")
        rec = {"val_z_visual_loss": v["z_visual_loss"], "val_z_loss": v["z_loss"]}
        for k in data:
            if k not in ("train", "valid"):
                rec[f"val_{k}_z_visual_loss"] = evaluate(k)["z_visual_loss"]
        return rec

    state_path = os.path.join(args.out, f"{name}_state.pt")
    best = {"val": float("inf"), "epoch": None}
    n_tr = 0 if args.eval_only else len(data["train"][2])
    perm, pos = None, n_tr  # position in the current permutation of the training slices (n_tr: draw a new one)
    if args.resume and os.path.exists(state_path):
        R = torch.load(state_path, map_location="cpu")
        predictor.load_state_dict(R["predictor"]); action_encoder.load_state_dict(R["action_encoder"]); proprio_encoder.load_state_dict(R["proprio_encoder"])
        opt_p.load_state_dict(R["opt_p"]); opt_a.load_state_dict(R["opt_a"])
        torch.set_rng_state(R["rng_cpu"])
        if dev.startswith("cuda") and R.get("rng_cuda") is not None:
            torch.cuda.set_rng_state(R["rng_cuda"])
        start_epoch, best = int(R["epoch"]), R["best"]
        if R.get("perm") is not None:
            perm, pos = R["perm"].to(tdev), int(R["pos"])
        emit({"model": name, "epoch": start_epoch, "note": f"resumed from {state_path}", "best": best})
    else:
        rec0 = evaluate_all()
        emit({"model": name, "epoch": start_epoch, **rec0, "original_log_val_z_visual_loss": S["val_z_visual_loss"],
              "note": "random initialization" if args.from_scratch else ("weights from " + args.init if init else "loaded weights, before any further training")})
        if not args.from_scratch:
            best = {"val": rec0["val_z_visual_loss"], "epoch": start_epoch}

    def weights(epoch):
        return {"model_name": name, "epoch": epoch, "predictor": predictor.state_dict(), "action_encoder": action_encoder.state_dict(),
                "proprio_encoder": proprio_encoder.state_dict()}

    if args.eval_only:
        return
    steps_per_epoch = args.ref_epoch_steps or (n_tr + B - 1) // B
    t0, step = time.time(), 0
    for epoch in range(start_epoch + 1, milestones[-1] + 1):  # start_epoch is the resumed epoch after --resume
        model.train()
        run, n_run, t_ep = 0.0, 0, time.time()
        for j in range(steps_per_epoch):  # without --ref_epoch_steps: one permutation per epoch, the last batch partial (as before)
            if pos >= n_tr:
                perm, pos = torch.randperm(n_tr, device=tdev), 0
            idx = perm[pos : pos + B]
            pos += B
            with amp():
                _, _, _, loss, comp = model(*batch("train", idx))
            opt_p.zero_grad(set_to_none=True); opt_a.zero_grad(set_to_none=True)
            loss.backward()
            opt_p.step(); opt_a.step()
            if j % 50 == 0:
                run += comp["z_visual_loss"].item(); n_run += 1
            step += 1
        rec = {"model": name, "epoch": epoch, "steps_total": epoch * steps_per_epoch, "data_passes": round(epoch * steps_per_epoch * B / n_tr, 3),
               "train_z_visual_loss_sampled": run / n_run, "it_per_s": step / (time.time() - t0), "epoch_it_per_s": steps_per_epoch / (time.time() - t_ep),
               "minutes": (time.time() - t0) / 60}
        if epoch in milestones or epoch % args.val_every == 0:
            rec.update(evaluate_all())
            if rec["val_z_visual_loss"] < best["val"]:
                best = {"val": rec["val_z_visual_loss"], "epoch": epoch}
                save_atomic(weights(epoch), os.path.join(args.out, f"{name}_best.pt"))
            rec["best_epoch"], rec["best_val_z_visual_loss"] = best["epoch"], best["val"]
        emit(rec)
        if epoch in milestones:
            save_atomic(weights(epoch), os.path.join(args.out, f"{name}_ep{epoch}.pt"))
        if epoch % args.state_every == 0 or epoch == milestones[-1]:
            save_atomic({**weights(epoch), "opt_p": opt_p.state_dict(), "opt_a": opt_a.state_dict(), "rng_cpu": torch.get_rng_state(),
                         "rng_cuda": torch.cuda.get_rng_state() if dev.startswith("cuda") else None, "best": best,
                         "perm": None if perm is None else perm.cpu(), "pos": pos}, state_path)
    print("done", flush=True)


if __name__ == "__main__":
    main()
