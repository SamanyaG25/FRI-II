"""
Collect image demonstrations with the scripted expert and save them to HDF5.

Per episode the file holds camera images, proprioception and expert action labels,
and NO object state (so nothing downstream can train on it). Roughly half of the
episodes get action noise and/or injected drops, so the data contains the expert
recovering and re-grasping.

    python collect_demos.py --episodes 400 --workers 8 --out data/demos.hdf5
"""

import argparse
import os

os.environ.setdefault("MUJOCO_GL", "egl")

import multiprocessing as mp

import h5py
import numpy as np

import color_sort_env as cse
from rollout import STRIDE

_env = _expert = None


def init_worker():
    global _env, _expert
    from color_sort_env import ColorSortEnv
    from scripted_expert import ScriptedExpert
    _env, _expert = ColorSortEnv(), ScriptedExpert()


def work(job):
    from rollout import run_episode
    seed, noise, drop = job
    ep = run_episode(_env, _expert, seed, act_noise=noise, drop_prob=drop)
    ep["noise"], ep["drop_prob"] = noise, drop
    return ep


def write_episode(g, ep):
    for k, v in ep["images"].items():
        g.create_dataset(k, data=v, compression="lzf")
    g.create_dataset("proprio", data=ep["proprio"])
    g.create_dataset("actions", data=ep["labels"])
    for k in ("seed", "length", "success", "n_correct", "regrasps", "forced_drops", "noise", "drop_prob"):
        g.attrs[k] = ep[k]


def write_header(f):
    f.attrs["stride"] = STRIDE
    f.attrs["control_hz"] = cse.CONTROL_HZ
    f.attrs["max_step_m"] = cse.MAX_STEP
    f.attrs["img_sizes"] = str(cse.IMG_SIZES)
    f.attrs["proprio_layout"] = "ee_pos(3) ee_cmd(3) grip_level(1) hand_closure(1)"
    f.attrs["act_layout"] = "dx dy dz (scaled by max_step_m), grip (>0 close); labels at every step, images every `stride` steps"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=400)
    parser.add_argument("--out", default="data/demos.hdf5")
    parser.add_argument("--seed", type=int, default=0, help="episode i uses seed (seed + i); eval seeds start at 100000")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--keep-failures", action="store_true", help="also keep episodes the expert did not finish")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    jobs = []
    for i in range(args.episodes):
        kind = rng.integers(4)      # clean / noisy / drops / noisy + drops
        jobs.append((args.seed + i, 0.15 if kind in (1, 3) else 0.0, 0.5 if kind in (2, 3) else 0.0))

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    kept = steps = regrasps = 0
    with h5py.File(args.out, "w") as f, mp.get_context("spawn").Pool(args.workers, init_worker) as pool:
        write_header(f)
        demos = f.create_group("demos")
        for n, ep in enumerate(pool.imap_unordered(work, jobs)):
            if not (ep["success"] or args.keep_failures):
                print(f"[{n + 1}/{len(jobs)}] seed {ep['seed']}: expert failed ({ep['n_correct']}/3), skipped")
                continue
            write_episode(demos.create_group(f"demo_{kept:04d}"), ep)
            kept += 1
            steps += ep["length"]
            regrasps += ep["regrasps"]
            if kept % 20 == 0:
                print(f"[{n + 1}/{len(jobs)}] kept {kept}, {steps} steps, {regrasps} re-grasps so far", flush=True)
        f.attrs["num_demos"] = kept

    print(f"saved {kept}/{len(jobs)} successful demos ({steps} steps, {regrasps} re-grasps) -> {args.out}")


if __name__ == "__main__":
    main()
