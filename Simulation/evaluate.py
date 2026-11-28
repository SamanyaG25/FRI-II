"""
Evaluate the image policy in simulation on unseen layouts (seeds 100000+).

    python evaluate.py --episodes 100 --workers 8              # success rate
    python evaluate.py --episodes 6 --video videos/            # also save mp4s to watch over ssh
    python evaluate.py --expert --episodes 100                 # scripted expert baseline
    python evaluate.py --episodes 5 --render                   # interactive viewer (needs a display)
    python evaluate.py --max-steps 750 --temporal-ensemble     # longer time limit, ACT-style chunk averaging
    python evaluate.py --seed-offset 200000 --episodes 40      # practice layouts (for choosing settings)

The policy only receives camera images and proprioception. The "success" metric
reads the simulator state, as the scorer must; the policy never does.
"""

import argparse
import os

os.environ.setdefault("MUJOCO_GL", "egl")

import multiprocessing as mp
import time

import numpy as np

from color_sort_env import CONTROL_HZ, N_OBJECTS, ColorSortEnv
from scripted_expert import ScriptedExpert

EVAL_SEED_OFFSET = 100_000   # far away from the seeds used for demo collection / DAgger
TE_DECAY = 0.01              # temporal ensembling weight decay (ACT default): exp(-k * i), i = 0 oldest
_state = {}


def init_worker(policy_path, expert, max_steps):
    import torch
    import color_sort_env
    torch.set_num_threads(1)
    color_sort_env.MAX_EPISODE_STEPS = max_steps
    _state["env"] = ColorSortEnv()
    if expert:
        _state["expert"] = ScriptedExpert()
    else:
        from policy import BCPolicy
        _state["policy"] = BCPolicy.load(policy_path, "cpu")


def run_one(job):
    seed, exec_steps, video_path, temporal, smooth = job
    env = _state["env"]
    expert, policy = _state.get("expert"), _state.get("policy")
    env.reset(seed=seed)
    if expert:
        expert.reset()
    writer = cam = None
    if video_path:
        import cv2
        import mujoco
        cam = mujoco.Renderer(env.model, 360, 480)
        writer = cv2.VideoWriter(video_path, cv2.VideoWriter_fourcc(*"mp4v"), CONTROL_HZ * 2, (480 * 2, 360))
    queue, done, info = [], False, {}
    chunks = []     # temporal ensembling: (step predicted at, chunk)
    prev_move = None  # action smoothing: last executed xyz move
    while not done:
        if expert:
            action = expert.act(env)
        elif temporal:
            # ACT-style temporal ensembling: predict a chunk every step, average all chunks covering this step
            t = env.steps
            chunks.append((t, policy.predict(env.render_images(), env.proprio())))
            chunks = [(t0, c) for t0, c in chunks if t - t0 < len(c)]
            preds = np.array([c[t - t0] for t0, c in chunks])          # oldest first
            w = np.exp(-TE_DECAY * np.arange(len(preds)))
            action = (w[:, None] * preds).sum(0) / w.sum()
        else:
            if not queue:
                queue = list(policy.predict(env.render_images(), env.proprio())[:exec_steps])
            action = queue.pop(0)
        if not expert and smooth < 1.0:
            # blend the xyz move with the previous one (damps back-and-forth jitter); grip left untouched
            action = np.array(action, dtype=np.float64)
            if prev_move is not None:
                action[:3] = smooth * action[:3] + (1 - smooth) * prev_move
            prev_move = action[:3].copy()
        _, _, done, info = env.step(action)
        if writer is not None:
            frames = []
            for name in ("front", "top"):
                cam.update_scene(env.data, camera=name)
                frames.append(cam.render())
            writer.write(np.hstack(frames)[..., ::-1])
    if writer is not None:
        writer.release()
    return {"seed": seed, "success": bool(info["success"]), "n_correct": int(info["n_correct"]),
            "steps": env.steps, "layout": ", ".join(f"{c} {s}" for s, c in zip(env.obj_shapes, env.obj_colors))}


def main_viewer(args):
    import mujoco.viewer
    from policy import BCPolicy
    env = ColorSortEnv()
    policy = None if args.expert else BCPolicy.load(args.policy, "cpu")
    expert = ScriptedExpert() if args.expert else None
    viewer = mujoco.viewer.launch_passive(env.model, env.data)
    viewer.cam.lookat[:] = [-0.15, 0.0, 0.2]
    viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 1.6, 200, -35
    for ep in range(args.episodes):
        env.reset(seed=EVAL_SEED_OFFSET + ep)
        if expert:
            expert.reset()
        queue, done = [], False
        while not done and viewer.is_running():
            if expert:
                action = expert.act(env)
            else:
                if not queue:
                    queue = list(policy.predict(env.render_images(), env.proprio())[:args.exec_steps])
                action = queue.pop(0)
            _, _, done, info = env.step(action)
            viewer.sync()
            time.sleep(1.0 / (CONTROL_HZ * args.speed))
        print(f"episode {ep}: {'success' if info['success'] else 'fail'} {info['n_correct']}/{N_OBJECTS}")
    while viewer.is_running():
        viewer.sync()
        time.sleep(0.05)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", default="checkpoints/bc_policy.pt")
    parser.add_argument("--expert", action="store_true", help="run the scripted expert instead")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--exec-steps", type=int, default=2,
                        help="actions executed from each predicted chunk before re-planning")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--video", default=None, help="directory: save an mp4 (front | top view) of every episode")
    parser.add_argument("--render", action="store_true", help="interactive viewer instead of a batch evaluation")
    parser.add_argument("--speed", type=float, default=1.0, help="viewer playback speed")
    parser.add_argument("--max-steps", type=int, default=500, help="episode time limit in control steps (20 per second)")
    parser.add_argument("--seed-offset", type=int, default=EVAL_SEED_OFFSET,
                        help="first layout seed (100000 = test layouts; use 200000 for practice layouts)")
    parser.add_argument("--temporal-ensemble", action="store_true",
                        help="predict every step and average overlapping chunks (ignores --exec-steps)")
    parser.add_argument("--smooth", type=float, default=1.0,
                        help="xyz move = s * new + (1 - s) * previous move; 1.0 = off. Grip is not smoothed")
    args = parser.parse_args()

    if args.render:
        return main_viewer(args)
    if args.video:
        os.makedirs(args.video, exist_ok=True)
    jobs = [(args.seed_offset + i, args.exec_steps,
             os.path.join(args.video, f"ep{i:03d}.mp4") if args.video else None, args.temporal_ensemble, args.smooth)
            for i in range(args.episodes)]
    with mp.get_context("spawn").Pool(min(args.workers, len(jobs)), init_worker,
                                      (args.policy, args.expert, args.max_steps)) as pool:
        results = pool.map(run_one, jobs, chunksize=1)
    for i, r in enumerate(results):
        print(f"episode {i:3d} (seed {r['seed']}): {'success' if r['success'] else 'fail   '}  "
              f"{r['n_correct']}/{N_OBJECTS} sorted  steps {r['steps']:3d}  [{r['layout']}]")
    succ = np.mean([r["success"] for r in results])
    print(f"\nsuccess rate (all {N_OBJECTS} sorted): {succ * 100:.1f}% ({sum(r['success'] for r in results)}/{len(results)})")
    print(f"objects sorted correctly: {np.mean([r['n_correct'] for r in results]) / N_OBJECTS * 100:.1f}%, "
          f"mean episode length {np.mean([r['steps'] for r in results]):.1f} steps")
    fails = [r for r in results if not r["success"]]
    timeouts = sum(r["steps"] >= args.max_steps for r in fails)
    print(f"failures: {len(fails)} = {timeouts} timeout (not all objects in a bin by step {args.max_steps}) "
          f"+ {len(fails) - timeouts} wrong bin (all binned, at least one wrong)")
    os._exit(0)     # skip the noisy EGL teardown


if __name__ == "__main__":
    main()
