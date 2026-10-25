"""
Evaluate a policy on unseen color-sorting layouts.

    python evaluate.py --policy checkpoints/bc_policy.pt --episodes 100
    python evaluate.py --expert --episodes 100           # scripted expert baseline

Watch it in the MuJoCo viewer (on macOS the viewer needs `mjpython`):
    mjpython evaluate.py --episodes 5 --render
    mjpython evaluate.py --episodes 5 --render --speed 0.5    # half speed

The viewer window stays open after the last episode until you close it.
Viewer controls: left-drag rotate, right-drag pan, scroll zoom, space pause.
"""

import argparse
import time

import numpy as np

from color_sort_env import CONTROL_HZ, N_OBJECTS, ColorSortEnv
from scripted_expert import ScriptedExpert

EVAL_SEED_OFFSET = 100_000   # far away from the seeds used for demo collection
PAUSE_BETWEEN_EPISODES_S = 1.5


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", default="checkpoints/bc_policy.pt")
    parser.add_argument("--expert", action="store_true", help="run the scripted expert instead")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--exec-steps", type=int, default=2,
                        help="actions executed from each predicted chunk before re-planning")
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--speed", type=float, default=1.0, help="viewer playback speed")
    args = parser.parse_args()

    env = ColorSortEnv()
    if args.expert:
        expert = ScriptedExpert()
    else:
        from policy import BCPolicy
        policy = BCPolicy.load(args.policy)

    viewer = None
    if args.render:
        import mujoco.viewer
        viewer = mujoco.viewer.launch_passive(env.model, env.data)
        viewer.cam.lookat[:] = [-0.15, 0.0, 0.2]
        viewer.cam.distance = 1.6
        viewer.cam.azimuth = 200
        viewer.cam.elevation = -35

    def show(seconds):
        """Keep the viewer drawing for `seconds` of wall time. Returns False if closed."""
        end = time.time() + seconds
        while time.time() < end:
            if not viewer.is_running():
                return False
            viewer.sync()
            time.sleep(0.02)
        return True

    successes, n_correct, lengths = [], [], []
    for ep in range(args.episodes):
        obs = env.reset(seed=EVAL_SEED_OFFSET + ep)
        if args.expert:
            expert.reset()
        if viewer is not None:
            layout = ", ".join(f"{c} {s}" for s, c in zip(env.obj_shapes, env.obj_colors))
            print(f"episode {ep:3d} objects: {layout}")
            if not show(0.5):
                break
        queue, done = [], False
        while not done:
            if args.expert:
                action = expert.act(env)
            else:
                if not queue:
                    queue = list(policy.predict(obs)[:args.exec_steps])
                action = queue.pop(0)
            obs, _, done, info = env.step(action)
            if viewer is not None:
                if not viewer.is_running():
                    break
                viewer.sync()
                time.sleep(1.0 / (CONTROL_HZ * args.speed))
        if viewer is not None and not viewer.is_running():
            break
        successes.append(info["success"])
        n_correct.append(info["n_correct"])
        lengths.append(env.steps)
        print(f"episode {ep:3d}: {'success' if info['success'] else 'fail   '}  "
              f"{info['n_correct']}/{N_OBJECTS} sorted  steps {env.steps}")
        if viewer is not None and not show(PAUSE_BETWEEN_EPISODES_S):
            break

    if successes:
        print(f"\nsuccess rate (all {N_OBJECTS} sorted): {np.mean(successes) * 100:.1f}% "
              f"({sum(successes)}/{len(successes)})")
        print(f"objects sorted correctly: {np.mean(n_correct) / N_OBJECTS * 100:.1f}%, "
              f"mean episode length {np.mean(lengths):.1f} steps")

    if viewer is not None and viewer.is_running():
        print("\ndone. viewer stays open; close the window (or Ctrl+C) to exit.")
        try:
            while viewer.is_running():
                viewer.sync()
                time.sleep(0.05)
        except KeyboardInterrupt:
            pass
        viewer.close()


if __name__ == "__main__":
    main()
