# Simulation: Image-Based Color Sorting with a Franka + LEAP Hand

**Image-only behavior cloning + DAgger** in MuJoCo: a policy that sees only camera images and the robot's own
joint/gripper state learns to sort 3 objects into matching colored bins, and to re-grasp after a drop.

**Result: 84% of 100 unseen layouts fully sorted (91% of objects), with 0 objects ever placed in a wrong bin.**

## Task

A **Franka Emika Panda arm with a LEAP hand** sorts **3 objects (a box, a cylinder and a sphere)** into
**3 colored bins (red, green, blue)**. Each object gets a random color, so two or three can share one. Every
object has to go into the bin matching its color, whatever its shape.

Each episode randomizes:
- object positions and the order of the shapes
- object colors
- **which slot each colored bin sits in**, so the policy has to read colors from the images and can't memorize locations

Success means all 3 objects are in their matching bins before the time limit. Control runs at 20 Hz: one
**step** is 1/20 s, in which the policy outputs one small hand movement (at most 1.5 cm) and an open/close
grip command.

## What the policy sees (and doesn't)

| Input | Details |
|---|---|
| Top camera | 96x96 RGB, looks down on the table and bins |
| Front camera | 64x96 RGB |
| Wrist camera | 64x64 RGB, mounted on the hand |
| Proprioception (8 numbers) | grasp-point position, commanded position, grip level, measured hand closure |

The policy **never** receives object positions, colors or bin locations. The simulator state is used only by
the scripted expert (to produce action labels) and by the scorer (to check which bin each object is in).

## Method

| Piece | Choice | Why |
|---|---|---|
| Simulator | **MuJoCo 3.2.7** | Fast, runs headless on the lab machine (`MUJOCO_GL=egl`). |
| Arm | **Franka Emika Panda** (MuJoCo Menagerie) | Same arm as the Isaac Lab / SCORE setup. |
| Hand | **LEAP Hand** (MuJoCo Menagerie) on the Panda flange | Same hand as the physical setup. |
| Arm control | Policy outputs a grasp-point position change; **damped-least-squares IK** turns it into 7 joint targets with the palm face-down | "Position control" setup from Diffusion Policy. |
| Hand control | One grip command drives all 16 hand joints along a **3-finger pinch synergy**: the thumb opposes the index + middle fingers. The ring finger stays extended so it doesn't hit the table, bins or other objects. | Keeps the action space small (4 numbers per step). |
| Expert | **Scripted expert** (`scripted_expert.py`) with privileged state. It picks the leftmost unsorted object and re-grasps if the object slips (>6 cm from the hand while holding). 100% success. | Stand-in for a human teleoperator; used only to produce labels. |
| Policy | 3 small conv encoders (spatial softmax + average pooling) + proprioception, then an MLP that predicts **a chunk of the next 4 actions** | Spatial softmax finds *where* things are, average pooling captures *what color*; action chunking is from Diffusion Policy / ACT. |
| Training | Behavior cloning on a GPU (bf16, EMA weights, random-shift and brightness image augmentation) | |
| Data | **500 expert demos**, then **DAgger** rounds of 150 episodes each | Plain BC on expert demos alone scored 0% (see below). |

### Why DAgger

A policy trained only on expert demos makes small mistakes, drifts into situations the expert never showed
(hand slightly off target, object dropped), and doesn't know how to recover. **DAgger** fixes this: the
partly-trained policy drives the robot, the expert labels every state the policy visits with the correct
action, and the policy is retrained on the combined data. Each round teaches it to recover from its own mistakes.
About half of the demos and DAgger episodes include action noise or forced drops near pick-up, so the data
contains re-grasps.

## Results (100 unseen test layouts, seeds 100000-100099)

**Progress over training** (`--exec-steps 2` unless noted; rows 1-4 were evaluated on 40-60 unseen layouts during training):

| Policy | All 3 sorted | Objects sorted correctly |
|---|---|---|
| BC, 500 expert demos only | 0% | 7% |
| DAgger round 1 | 0% | 11% |
| DAgger round 2 | 7.5% | 42% |
| DAgger round 3 (`checkpoints/best.pt`) | 65% | 78% |
| Round 3, `--exec-steps 4`, 100 layouts, **25 s limit (500 steps)** | 62% | 80.7% |
| **Round 3, `--exec-steps 4`, 100 layouts, 37.5 s limit (750 steps)** | **84%** | **91.0%** |

**Failure breakdown.** At the 25 s limit, all 38 failures were timeouts and none were wrong bins: the policy
always sorted correctly but sometimes didn't finish in time. It hesitates and makes small back-and-forth
corrections while lining up over an object before grasping. With 37.5 s, 22 of those 38 episodes finished; the
remaining 16 failures are still all timeouts. The policy itself was not changed, only the evaluation time limit.
On a separate set of 100 practice layouts (seeds 200000+) the same setting scored 83%, so the gain is not
specific to the test layouts.

**What didn't help:** more DAgger rounds with pure on-policy data (rounds 4-5 dropped to 22.5% and 2.5%),
training from scratch on the round-3 data (0%), and further fine-tuning of round 3 with new data (47.5%).

**Known limits:** the open hand can't grasp objects at x > ~0.04 m (the fingers hit the bin walls). The
hesitation before grasping is the main remaining weakness; fixing it would need retraining (e.g. more data on
the alignment phase or a diffusion action head).

## Setup

```bash
cd Simulation
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
# robot models (Franka + LEAP, ~50 MB), see assets/README.md
git clone --depth 1 --filter=blob:none --sparse \
    https://github.com/google-deepmind/mujoco_menagerie.git assets/menagerie
git -C assets/menagerie sparse-checkout set franka_emika_panda leap_hand
export MUJOCO_GL=egl     # headless rendering
```

## Run it

```bash
# final result: 84% on 100 unseen layouts
.venv/bin/python evaluate.py --policy checkpoints/best.pt --episodes 100 --exec-steps 4 --max-steps 750

# same policy with the original 25 s limit: 62%
.venv/bin/python evaluate.py --policy checkpoints/best.pt --episodes 100 --exec-steps 4

# save videos (front | top view) of each episode
.venv/bin/python evaluate.py --policy checkpoints/best.pt --episodes 5 --exec-steps 4 --max-steps 750 --video videos/demo

# scripted expert baseline (100% in our checks)
.venv/bin/python evaluate.py --expert --episodes 100
```

The output lists every episode (sorted count, steps used, layout) and ends with the success rate and a failure
breakdown (timeout vs wrong bin). `--seed-offset 200000` evaluates on separate practice layouts.

Rebuilding the policy from scratch:

```bash
.venv/bin/python collect_demos.py --episodes 500 --out data/demos.hdf5          # expert demos
.venv/bin/python train_bc.py --data data/demos.hdf5 --out checkpoints/bc_policy.pt
./dagger_loop.sh 1 3                                                         # DAgger rounds -> checkpoints/bc_r*.pt
```

`dagger_loop.sh` subsamples older data (e.g. `data/demos.hdf5:0.25` = first 25% of episodes) to keep the
training set around 100k samples, so it fits in RAM.

## Videos

- `videos/best/`: 5 of the fastest successful episodes of the final policy, plus `success_after_25s_ep011.mp4`, which finished at 30 s and so only succeeds with the longer limit (front | top view)
- `videos/final_750/`: all 100 test episodes of the final run (`ep000.mp4` = test layout 0)

## Files

- `color_sort_env.py`: scene, Franka + LEAP assembly, arm IK, LEAP pinch synergy, cameras (`render_images`), proprioception (`proprio`), randomization, in-bin and success checks
- `scripted_expert.py`: privileged waypoint expert with re-grasp recovery (labels only)
- `rollout.py`: one episode with expert labels at every step; optional policy execution (DAgger), action noise and forced drops
- `collect_demos.py`: expert demos -> HDF5 (images, proprioception, actions; no object state)
- `dagger.py`: one DAgger round -> HDF5
- `policy.py`: image + proprioception policy with action chunking
- `train_bc.py`: GPU training (`--data file.hdf5:fraction`, `--init` warm start)
- `evaluate.py`: parallel evaluation on unseen layouts (`--max-steps`, `--exec-steps`, `--video`, `--seed-offset`)
- `dagger_loop.sh`: train -> evaluate -> collect loop over DAgger rounds
- `final_evals.sh`: the final-report time-limit evaluations
- `NOTES.md`: experiment log
- `assets/README.md`: where the robot models come from
