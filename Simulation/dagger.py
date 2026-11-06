"""
DAgger round: run the current image policy in simulation (optionally mixed with the
expert), and record every visited state's images + proprioception with the expert's
action as the label. Training on this teaches the policy what to do in the
off-distribution states it creates itself: after a slip, a missed grasp, a drop.

    python dagger.py --policy checkpoints/bc_policy.pt --out data/dagger_1.hdf5 --episodes 150 --beta 0.3 --round 1

The labels come from the scripted expert (a stand-in for a human teleoperator who
sees the true scene). The policy's INPUTS stay images + proprioception only.
"""

import argparse
import os

os.environ.setdefault("MUJOCO_GL", "egl")

import multiprocessing as mp

import h5py
import numpy as np

from collect_demos import write_episode, write_header

_state = {}


def init_worker(policy_path):
    import torch
    torch.set_num_threads(1)
    from color_sort_env import ColorSortEnv
    from policy import BCPolicy
    from scripted_expert import ScriptedExpert
    _state.update(env=ColorSortEnv(), expert=ScriptedExpert(), policy=BCPolicy.load(policy_path, "cpu"))


def work(job):
    from rollout import run_episode
    seed, beta, noise, drop, exec_steps = job
    ep = run_episode(_state["env"], _state["expert"], seed, policy=_state["policy"], beta=beta,
                     exec_steps=exec_steps, act_noise=noise, drop_prob=drop)
    ep["noise"], ep["drop_prob"] = noise, drop
    return ep


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", default="checkpoints/bc_policy.pt")
    parser.add_argument("--out", default="data/dagger_1.hdf5")
    parser.add_argument("--episodes", type=int, default=150)
    parser.add_argument("--beta", type=float, default=0.3, help="probability that a chunk is executed by the expert")
    parser.add_argument("--round", type=int, default=1, help="used to pick fresh seeds (10000 * round + i)")
    parser.add_argument("--exec-steps", type=int, default=2)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--drop-prob", type=float, default=0.3, help="also inject slips into policy rollouts")
    args = parser.parse_args()

    jobs = [(10_000 * args.round + i, args.beta, 0.0, args.drop_prob, args.exec_steps) for i in range(args.episodes)]
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    succ = steps = n = 0
    with h5py.File(args.out, "w") as f, mp.get_context("spawn").Pool(args.workers, init_worker, (args.policy,)) as pool:
        write_header(f)
        demos = f.create_group("demos")
        for ep in pool.imap_unordered(work, jobs):
            write_episode(demos.create_group(f"demo_{n:04d}"), ep)
            n += 1
            succ += ep["success"]
            steps += ep["length"]
        f.attrs["num_demos"] = n
    print(f"round {args.round} (beta {args.beta}): policy+expert rollouts succeeded {succ}/{n} "
          f"({100 * succ / n:.0f}%), {steps} steps -> {args.out}")


if __name__ == "__main__":
    main()
