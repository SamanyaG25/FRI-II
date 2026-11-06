"""
One episode of data collection, shared by collect_demos.py (expert demos) and
dagger.py (policy rollouts relabeled by the expert).

Every step the (privileged) scripted expert says what it would do from the current
state: that is the training label. Who actually executes can differ:
  * the expert  (plain demos), optionally with action noise (DART-style) so the data
    contains states slightly off the ideal path
  * the learned policy (DAgger), mixed with the expert with probability `beta`
Randomly, the hand is forced open while carrying an object (a drop), so the data
contains the object lying somewhere on the table and the expert's re-grasp.

Only camera images, proprioception and the labels are recorded. No object state.
"""

import numpy as np

from color_sort_env import MAX_STEP  # noqa: F401  (re-exported for convenience)

DROP_MAX_X = -0.02
NOISE_PHASES = ("approach", "carry", "rise")   # noise only in free space, not during the precise grasp
STRIDE = 2   # images/proprio are stored every STRIDE steps; labels at every step


def run_episode(env, expert, seed, policy=None, beta=1.0, exec_steps=2,
                act_noise=0.0, drop_prob=0.0, stride=STRIDE):
    rng = np.random.default_rng(seed + 7_000_003)
    env.reset(seed=seed)
    expert.reset()
    ims = {k: [] for k in ("top", "front", "wrist")}
    prop, labels = [], []
    queue, queue_is_expert = [], True
    noise = np.zeros(3)
    forced_open, drop_wait, carry_seen = 0, -1, set()
    n_forced = 0
    done, t = False, 0
    while not done:
        label = expert.act(env)

        # --- forced drop bookkeeping (only while the hand carries an object)
        # Slips happen right after the pick-up. Drops are only injected near the pick-up
        # area (x < DROP_MAX_X): further out, the open hand cannot reach down next to
        # the bin walls, so an object dropped there could not be re-grasped.
        if forced_open == 0 and drop_wait < 0 and expert.phase in ("lift", "carry") and expert.idx not in carry_seen:
            carry_seen.add(expert.idx)
            if rng.random() < drop_prob:
                drop_wait = int(rng.integers(0, 8))
        if drop_wait > 0:
            drop_wait -= 1
        elif drop_wait == 0:
            if env.ee_pos[0] < DROP_MAX_X:
                forced_open = int(rng.integers(8, 14))
                n_forced += 1
            drop_wait = -1

        images = env.render_images() if t % stride == 0 else None
        p = env.proprio()
        if t % stride == 0:
            for k in ims:
                ims[k].append(images[k])
            prop.append(p)

        # --- which action is executed
        if forced_open > 0:
            label = np.array([0, 0, 0, -1], dtype=np.float32)    # wait for the object to fall
            action = label.copy()
            forced_open -= 1
            queue = []
        else:
            if not queue:
                queue_is_expert = policy is None or rng.random() < beta
                if queue_is_expert:
                    queue = [None] * exec_steps          # filled with the expert's action each step
                else:
                    if images is None:
                        images = env.render_images()
                    queue = list(policy.predict(images, p)[:exec_steps])
            a = queue.pop(0)
            action = label.copy() if a is None else np.asarray(a, dtype=np.float32).copy()
            if act_noise > 0 and expert.phase in NOISE_PHASES:
                noise = 0.8 * noise + act_noise * rng.standard_normal(3)
                action[:3] = np.clip(action[:3] + noise, -1, 1)
        labels.append(label)
        _, _, done, info = env.step(action)
        t += 1

    return {
        "images": {k: np.stack(v) for k, v in ims.items()},
        "proprio": np.stack(prop).astype(np.float32),
        "labels": np.stack(labels).astype(np.float32),
        "success": bool(info["success"]), "n_correct": int(info["n_correct"]),
        "length": t, "regrasps": int(expert.regrasps), "forced_drops": n_forced, "seed": int(seed),
    }
