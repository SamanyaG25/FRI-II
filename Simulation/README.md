# Simulation: Color Sorting with a Franka + LEAP Hand (CPU-only)

Minimal version of the FRI II plan: **demos collected in sim → HDF5 → behavior cloning policy → evaluated on unseen layouts**. Runs on a laptop CPU with no GPU.

## Task

A **Franka Emika Panda arm with a LEAP dexterous hand** sorts **3 objects (a box, a cylinder and a sphere)** into **3 colored bins (red, green, blue)**. Each object gets a random color, so two or three can share one. The robot has to drop every object into the bin that matches its color, whatever its shape.

Each episode randomizes:
- object positions and the order of the shapes
- object colors
- **which slot each colored bin sits in**, so the policy has to read colors and can't memorize locations

Success means all 3 objects are in their matching bins. Control runs at 20 Hz, with at most 500 steps per episode.

## What's used and why

| Piece | Choice | Why |
|---|---|---|
| Simulator | **MuJoCo 3.2.7** (`pip install mujoco`) | Isaac Lab needs an NVIDIA GPU. MuJoCo runs on a Mac CPU at roughly 300+ control steps/sec with this robot. |
| Arm | **Franka Emika Panda**, 7 joints, from MuJoCo Menagerie | The arm in the paper's Isaac Lab / SCORE setup. The base is planted at the table edge. |
| Hand | **LEAP Hand**, 16 joints, from MuJoCo Menagerie, mounted on the Panda flange | The same hand as the physical setup, so it continues the earlier work. |
| Arm control | Policy outputs a grasp-point position delta. **Damped-least-squares IK** turns it into 7 joint targets, holding the palm face-down. | The "position control" setup from Diffusion Policy. A weak pull toward an elbow-up home posture keeps the arm looking natural. |
| Hand control | One grip command drives all 16 joints along a **pinch synergy**: the thumb opposes the index + middle fingers | Hand poses are solved with fingertip IK at 15 fingertip gaps, so closing moves the tips straight toward each other at grasp height. The servo target goes past contact, so the fingers squeeze and stop on whatever shape is there. |
| Demonstrations | **Scripted expert** (`scripted_expert.py`) | Stands in for teleoperation. It sorts objects one at a time, in slot order. Failed demos are skipped. |
| Policy | **MLP with action chunking**: predicts the next 4 actions and runs 2 before predicting again | Uses Diffusion Policy's action-sequence idea without the diffusion model. |
| Observations | Low-dimensional state: grasp point and hand closure; for each object its position, color one-hot, shape one-hot and an in-bin flag; bin positions ordered by color | Color comes in as a label rather than from camera pixels, which keeps it light. |

## Setup

```bash
cd Simulation
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
source .venv/bin/activate
# robot models (Franka + LEAP, ~50 MB), see assets/README.md
git clone --depth 1 --filter=blob:none --sparse \
    https://github.com/google-deepmind/mujoco_menagerie.git assets/menagerie
git -C assets/menagerie sparse-checkout set franka_emika_panda leap_hand
```

## Run it

```bash
python collect_demos.py                       # 1000 demos -> data/demos.hdf5      (~14 min)
python train_bc.py                            # -> checkpoints/bc_policy.pt        (~3 min)
python evaluate.py --episodes 100             # success rate on unseen layouts
python evaluate.py --expert --episodes 100    # scripted expert baseline

# watch it (macOS needs mjpython for the viewer)
mjpython evaluate.py --episodes 5 --render
mjpython evaluate.py --episodes 5 --render --speed 0.5   # slow motion
mjpython evaluate.py --expert --episodes 5 --render      # watch the demonstrator
```

The viewer **stays open after the last episode** until you close the window or press Ctrl+C. It pauses 1.5 s between episodes, and the terminal prints each episode's objects and result. Viewer controls: left-drag rotates, right-drag pans, scroll zooms, space pauses.

Eval seeds start at 100000, so the policy never sees the layouts it was trained on.

## Results (CPU, MacBook, 100 unseen layouts)

| | Actions run per prediction | All 3 sorted | Objects sorted correctly |
|---|---|---|---|
| **BC policy, 1000 demos** | **2** (default) | **95%** | **97.0%** |
| BC policy, 1000 demos | 1 | 56% | 74.7% |
| Scripted expert | n/a | 100% | 100% |

The expert also succeeded on all 1000 training demos. Collecting them took about 14 min and training about 4 min, both on CPU.

## Files

- `color_sort_env.py`: scene (bins, objects), Franka + LEAP assembly (`build_model`), arm IK (`_solve_ik`), LEAP pinch synergy (`solve_pinch_synergy`, `hand_pose`), randomization, in-bin and success checks
- `scripted_expert.py`: waypoint-based demonstrator (approach, center, pinch, lift, carry to the matching bin, drop)
- `collect_demos.py`: runs the expert and logs `demos/demo_XXXX/{obs, actions, joint_pos}` to HDF5. `joint_pos` holds 7 Panda + 16 LEAP joint angles, and each episode's shapes and colors are stored too.
- `policy.py`: BC MLP policy with observation normalization stored in the checkpoint
- `train_bc.py`: supervised training on (obs → action chunk)
- `evaluate.py`: success rate on unseen layouts, with an optional viewer that stays open
- `assets/README.md`: where the robot models come from and how to download them

## Notes on the hand

- The LEAP fingertip pads are about 3.6 cm wide and reach 2 cm below the pinch point. The open pose leaves about 3 cm of clearance on each side of an object, and the expert keeps the pads 5 mm above the table.
- The open hand reaches about 9 cm from the grasp point. Objects therefore spawn at least 13 cm apart and away from the bins, so the fingers don't land on a neighbor or a bin wall.
- The hand uses the Menagerie LEAP servo gains (kp = 3), so grip force comes from how far past contact the target is (`GAP_CLOSED`).

## Natural next steps (not done here)

1. Get color and shape from a camera image or point cloud (DP3) instead of labels.
2. Use more of the hand: per-finger actions or several synergies instead of a single pinch.
3. Keyboard/Vive + glove teleop in the viewer to replace the scripted expert (closer to the physical pipeline).
4. Diffusion action head in place of the MLP.
5. MimicGen-style data generation.
