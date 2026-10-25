"""
Collect color-sorting demonstrations with the scripted expert and save them
to HDF5 (one group per episode, same idea as the real-robot teleop logs).

    python collect_demos.py --episodes 1000 --out data/demos.hdf5
"""

import argparse
import os

import h5py
import numpy as np

import color_sort_env as cse
from color_sort_env import ColorSortEnv
from scripted_expert import ScriptedExpert


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--out", default="data/demos.hdf5")
    parser.add_argument("--seed", type=int, default=0,
                        help="episode i uses seed (seed + i); keep eval seeds separate")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    env, expert = ColorSortEnv(), ScriptedExpert()
    kept = 0

    with h5py.File(args.out, "w") as f:
        f.attrs["control_hz"] = cse.CONTROL_HZ
        f.attrs["max_step_m"] = cse.MAX_STEP
        f.attrs["obs_dim"] = cse.OBS_DIM
        f.attrs["act_dim"] = cse.ACT_DIM
        f.attrs["obs_layout"] = ("ee_pos(3) hand_closure(1) | per object x3: pos(3) pos-ee(3) color_onehot(3: "
                               "red green blue) shape_onehot(3: box cylinder sphere) in_bin(1) | "
                               "bin_pos red(3) green(3) blue(3)")
        f.attrs["act_layout"] = "dx dy dz (scaled by max_step_m), grip (>0 close)"
        f.attrs["joint_layout"] = "panda joint1-7, then LEAP " + " ".join(j.split("/")[1] for j in cse.HAND_JOINTS)
        f.attrs["robot"] = "Franka Emika Panda + LEAP Hand (MuJoCo Menagerie)"
        demos = f.create_group("demos")

        for i in range(args.episodes):
            obs = env.reset(seed=args.seed + i)
            expert.reset()
            obs_buf, act_buf, joint_buf = [], [], []
            done = False
            while not done:
                action = expert.act(env)
                obs_buf.append(obs)
                act_buf.append(action)
                joint_buf.append(env.joint_pos)
                obs, _, done, info = env.step(action)

            if not info["success"]:
                print(f"episode {i}: expert failed, skipping")
                continue
            g = demos.create_group(f"demo_{kept:04d}")
            g.create_dataset("obs", data=np.array(obs_buf, dtype=np.float32))
            g.create_dataset("actions", data=np.array(act_buf, dtype=np.float32))
            g.create_dataset("joint_pos", data=np.array(joint_buf, dtype=np.float32))
            g.attrs["object_shapes"] = env.obj_shapes
            g.attrs["object_colors"] = env.obj_colors
            g.attrs["seed"] = args.seed + i
            g.attrs["length"] = len(act_buf)
            kept += 1

        f.attrs["num_demos"] = kept

    print(f"saved {kept}/{args.episodes} successful demos -> {args.out}")


if __name__ == "__main__":
    main()
