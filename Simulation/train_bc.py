"""
Train the image-based behavior cloning policy on one or more HDF5 datasets
(collect_demos.py / dagger.py output). Uses the GPU if there is one.

    python train_bc.py --data data/demos.hdf5 --out checkpoints/bc_policy.pt --iters 20000
    # DAgger: fine-tune on demos + relabeled policy rollouts
    python train_bc.py --data data/demos.hdf5 data/dagger_1.hdf5 --init checkpoints/bc_policy.pt \
                       --out checkpoints/bc_policy.pt --iters 8000

Training inputs: camera images + proprioception. Targets: the expert's action chunk.
Nothing else is read from the files, and they contain no object state anyway.
"""

import argparse
import copy
import os
import time

import h5py
import numpy as np
import torch
import torch.nn.functional as F

from color_sort_env import IMG_SIZES, PROPRIO_DIM
from policy import CAMERAS, BCPolicy


def load_dataset(paths, horizon, val_frac=0.05):
    """-> dict with uint8 image tensors per camera, proprio, action chunks, and a train/val split by episode."""
    imgs = {c: [] for c in CAMERAS}
    prop, chunks, ep_id = [], [], []
    n_ep = 0
    for path in paths:
        path, _, frac = path.partition(":")          # "file.hdf5:0.5" = use the first half of its episodes
        with h5py.File(path, "r") as f:
            stride = int(f.attrs["stride"])
            names = sorted(f["demos"])
            for name in names[:int(np.ceil(len(names) * float(frac or 1)))]:
                g = f["demos"][name]
                act = g["actions"][:]
                n = len(g["proprio"])
                t = np.arange(n) * stride
                idx = np.minimum(t[:, None] + np.arange(horizon)[None, :], len(act) - 1)
                for c in CAMERAS:
                    imgs[c].append(g[c][:])
                prop.append(g["proprio"][:])
                chunks.append(act[idx])
                ep_id.append(np.full(n, n_ep))
                n_ep += 1
    ep_id = np.concatenate(ep_id)
    rng = np.random.default_rng(0)
    val_eps = rng.choice(n_ep, max(1, int(n_ep * val_frac)), replace=False)
    is_val = np.isin(ep_id, val_eps)
    data = {"imgs": {c: torch.from_numpy(np.concatenate(imgs[c])) for c in CAMERAS},
            "prop": torch.from_numpy(np.concatenate(prop)),
            "chunks": torch.from_numpy(np.concatenate(chunks)),
            "train_idx": torch.from_numpy(np.flatnonzero(~is_val)),
            "val_idx": torch.from_numpy(np.flatnonzero(is_val))}
    print(f"loaded {n_ep} episodes, {len(ep_id)} samples ({len(data['train_idx'])} train / {len(data['val_idx'])} val)")
    return data


def get_batch(data, idx, device, augment):
    imgs = {}
    for c in CAMERAS:
        x = data["imgs"][c][idx].to(device, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
        if augment:
            x = random_shift(x, pad=4)
            x = x * (1 + 0.15 * (torch.rand(len(x), 1, 1, 1, device=device) - 0.5)) \
                + 0.06 * (torch.rand(len(x), 1, 1, 1, device=device) - 0.5)
        imgs[c] = x.clamp(0, 1)
    return imgs, data["prop"][idx].to(device), data["chunks"][idx].to(device)


def random_shift(x, pad):
    """Random integer translation by up to `pad` pixels (replicate padding), per sample."""
    b, c, h, w = x.shape
    xp = F.pad(x, (pad,) * 4, mode="replicate")
    oy = torch.randint(0, 2 * pad + 1, (b,), device=x.device)
    ox = torch.randint(0, 2 * pad + 1, (b,), device=x.device)
    rows = (torch.arange(h, device=x.device)[None] + oy[:, None])[:, None, :, None]
    cols = (torch.arange(w, device=x.device)[None] + ox[:, None])[:, None, None, :]
    return xp[torch.arange(b, device=x.device)[:, None, None, None],
              torch.arange(c, device=x.device)[None, :, None, None], rows, cols]


@torch.no_grad()
def validate(model, data, device, bs=256):
    model.eval()
    tot, n, grip_err = 0.0, 0, 0.0
    idx = data["val_idx"]
    for i in range(0, len(idx), bs):
        imgs, prop, tgt = get_batch(data, idx[i:i + bs], device, augment=False)
        pred = model(imgs, prop)
        tot += F.l1_loss(pred, tgt, reduction="sum").item()
        grip_err += ((pred[..., 3] > 0) != (tgt[..., 3] > 0)).float().sum().item()
        n += tgt.numel()
    model.train()
    return tot / n, grip_err / (len(idx) * model.horizon)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", nargs="+", default=["data/demos.hdf5"])
    parser.add_argument("--out", default="checkpoints/bc_policy.pt")
    parser.add_argument("--init", default=None, help="warm start from this checkpoint")
    parser.add_argument("--horizon", type=int, default=4, help="actions predicted per step")
    parser.add_argument("--iters", type=int, default=20000)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)
    data = load_dataset(args.data, args.horizon)

    if args.init:
        model = BCPolicy.load(args.init, device).train()
    else:
        model = BCPolicy(horizon=args.horizon).to(device)
        prop = data["prop"][data["train_idx"]]
        model.prop_mean.copy_(prop.mean(0))
        model.prop_std.copy_(prop.std(0) + 1e-3)
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.iters, pct_start=0.05)
    train_idx = data["train_idx"]
    t0, run = time.time(), 0.0
    for it in range(1, args.iters + 1):
        idx = train_idx[torch.randint(len(train_idx), (args.batch,))]
        imgs, prop, tgt = get_batch(data, idx, device, augment=True)
        with torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16, enabled=device == "cuda"):
            pred = model(imgs, prop)
        loss = F.l1_loss(pred.float(), tgt)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        decay = min(0.999, (1 + it) / (10 + it))
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.lerp_(pm, 1 - decay)
        run = 0.98 * run + 0.02 * loss.item() if it > 1 else loss.item()
        if it % 500 == 0 or it == args.iters:
            vl, ge = validate(ema, data, device)
            print(f"iter {it:6d}  train L1 {run:.4f}  val L1 {vl:.4f}  val grip err {ge * 100:.1f}%  "
                  f"{it / (time.time() - t0):.1f} it/s", flush=True)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    ema.save(args.out)
    print(f"saved policy -> {args.out}")


if __name__ == "__main__":
    main()
