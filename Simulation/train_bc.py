"""
Train the behavior cloning policy on the HDF5 demos (CPU).

    python train_bc.py --data data/demos.hdf5 --out checkpoints/bc_policy.pt
"""

import argparse
import os

import h5py
import numpy as np
import torch
import torch.nn.functional as F

from policy import BCPolicy


def load_dataset(path, horizon):
    """Build (obs, action_chunk) pairs. Chunks running past the episode end are
    padded by repeating the last action."""
    obs_all, chunks_all = [], []
    with h5py.File(path, "r") as f:
        for name in f["demos"]:
            obs = f["demos"][name]["obs"][:]
            act = f["demos"][name]["actions"][:]
            T = len(act)
            idx = np.minimum(np.arange(T)[:, None] + np.arange(horizon)[None, :], T - 1)
            obs_all.append(obs)
            chunks_all.append(act[idx])
    return np.concatenate(obs_all), np.concatenate(chunks_all)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/demos.hdf5")
    parser.add_argument("--out", default="checkpoints/bc_policy.pt")
    parser.add_argument("--horizon", type=int, default=4, help="actions predicted per step")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    obs, chunks = load_dataset(args.data, args.horizon)
    print(f"dataset: {len(obs)} samples, obs {obs.shape[1:]}, action chunk {chunks.shape[1:]}")

    policy = BCPolicy(obs.shape[1], chunks.shape[2], args.horizon)
    policy.obs_mean.copy_(torch.from_numpy(obs.mean(0)))
    policy.obs_std.copy_(torch.from_numpy(obs.std(0) + 1e-6))

    obs_t, chunks_t = torch.from_numpy(obs), torch.from_numpy(chunks)
    opt = torch.optim.AdamW(policy.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    for epoch in range(1, args.epochs + 1):
        perm = torch.randperm(len(obs_t))
        total = 0.0
        for i in range(0, len(perm), args.batch):
            b = perm[i:i + args.batch]
            loss = F.mse_loss(policy(obs_t[b]), chunks_t[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(b)
        sched.step()
        if epoch == 1 or epoch % 10 == 0:
            print(f"epoch {epoch:4d}  loss {total / len(obs_t):.5f}")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    policy.save(args.out)
    print(f"saved policy -> {args.out}")


if __name__ == "__main__":
    main()
