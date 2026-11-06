"""
Color-sorting environment in MuJoCo (CPU only).

Robot: Franka Emika Panda arm (7 joints) with a LEAP Hand (16 joints) as the end
effector, the same arm + hand pairing used in Isaac Lab / SCORE. Both models
come from MuJoCo Menagerie (see assets/README.md) and are combined at load time.
The arm base is bolted to the table edge.

The policy acts in end-effector space (the Diffusion Policy setup):
  * arm:  each control step the commanded grasp-point position is turned into 7
          joint targets with damped-least-squares IK. The IK also holds the palm
          face-down with the fingers pointing away from the robot.
  * hand: one grip scalar drives all 16 hand joints along a pinch synergy, from
          an open pre-grasp pose to a closed thumb-vs-index/middle pinch. The
          joint servos stop wherever the fingers meet the object, so the same
          command grasps a box, a cylinder or a sphere.

Task: three objects (a box, a cylinder and a sphere, in random order and
positions, each a random color) must each be dropped into the bin of the
matching color. The three bins (red, green, blue) are shuffled between three
slots every episode, so the policy has to read the colors to know where to go.
Objects are listed in a fixed slot order, and the expert sorts them in that order.

Action (4,), each in [-1, 1]:
    [dx, dy, dz]  -> grasp-point target delta, scaled by MAX_STEP meters
    grip          -> > 0 close hand, <= 0 open hand

Observations
    * images (what the learned policy sees): render_images() -> dict of uint8 RGB
      images from three cameras (top, front, wrist), see IMG_SIZES.
    * proprioception (also given to the policy): proprio() -> robot's own state only
      (grasp point, commanded grasp point, grip level, measured hand closure).
    * `_obs()` / OBS_DIM: a PRIVILEGED simulator-state vector (object poses, colors,
      bin positions...). Only the scripted expert's labelling logic and debugging may
      use it; it must never be an input of the learned policy or be stored in datasets.
"""

import os

import numpy as np
import mujoco

CONTROL_HZ = 20
SIM_DT = 0.002
N_SUBSTEPS = int(round(1.0 / (CONTROL_HZ * SIM_DT)))
MAX_STEP = 0.015          # meters of EE motion per control step at |action| = 1
MAX_EPISODE_STEPS = 500

WORKSPACE_LO = np.array([-0.21, -0.24, 0.015])   # limits on the commanded ee position
WORKSPACE_HI = np.array([0.24, 0.24, 0.30])

COLORS = ("red", "green", "blue")
COLOR_RGBA = {"red": (0.85, 0.15, 0.15, 1), "green": (0.15, 0.7, 0.2, 1), "blue": (0.15, 0.3, 0.85, 1)}
SHAPES = ("box", "cylinder", "sphere")
N_OBJECTS = 3

# object geometry: half-height of each shape (its resting center height)
BOX_HALF = 0.02
CYL_RADIUS, CYL_HALF_LEN = 0.02, 0.025
SPHERE_RADIUS = 0.022
SHAPE_REST_Z = {"box": BOX_HALF, "cylinder": CYL_HALF_LEN, "sphere": SPHERE_RADIUS}

# the open LEAP hand reaches ~9 cm from the grasp point along x, so objects spawn
# well clear of the bins and of each other
OBJ_SPAWN_LO = np.array([-0.19, -0.20])
OBJ_SPAWN_HI = np.array([-0.03, 0.20])
MIN_OBJ_DIST = 0.13

# bins: open boxes along the far side of the table, colors shuffled across slots
BIN_SLOTS = np.array([[0.17, -0.17, 0.0], [0.17, 0.0, 0.0], [0.17, 0.17, 0.0]])
BIN_HALF = 0.065          # half of the inner opening
BIN_WALL_H = 0.06
BIN_WALL_T = 0.005
BIN_FILL_H = 0.20          # an unheld object over a bin, below this height, counts as in it

# robot
MENAGERIE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "menagerie")
BASE_POS = np.array([-0.55, 0.0, 0.0])    # Panda base, planted at the table edge
ARM_HOME = np.array([0.0, -0.3, 0.0, -2.2, 0.0, 1.9, 0.0])   # elbow-up reference posture
ARM_JOINTS = tuple(f"panda/joint{i}" for i in range(1, 8))
HAND_JOINTS = tuple("leap/" + j for j in (
    "if_mcp", "if_rot", "if_pip", "if_dip", "mf_mcp", "mf_rot", "mf_pip", "mf_dip",
    "rf_mcp", "rf_rot", "rf_pip", "rf_dip", "th_cmc", "th_axl", "th_mcp", "th_ipl"))

# LEAP pinch synergy. The thumb tip opposes the index + middle tips (PINCH_SPREAD
# apart) at PINCH_POINT, in the palm frame 10 cm below the palm, which is also the
# policy's "ee" point. Hand poses are solved with fingertip IK for a series of
# fingertip gaps, so closing moves the tips straight toward each other at the
# grasp height (a parallel pinch) instead of sweeping arcs. The ring finger
# stays extended, out of the way.
PINCH_POINT = (0.0, -0.015, -0.10)
PINCH_SPREAD = 0.03
PINCH_GAPS = np.linspace(0.14, 0.0, 15)   # keyframe gaps between fingertip frames (m), open -> closed
TIP_PAD = 0.036           # width of a LEAP fingertip pad; surfaces touch at gap = TIP_PAD
TIP_DROP = 0.02           # fingertip pads reach this far below PINCH_POINT
GAP_OPEN = 0.14           # ~3 cm clearance each side of a 4.4 cm object
GAP_CLOSED = 0.06         # past contact (~0.08 for these objects): the servos keep squeezing
GRIP_RATE = 0.1           # hand closure change per control step (open -> closed in 10 steps)

WRIST_CAM_OFFSET = (0.0, -0.12, 0.06)    # wrist camera position relative to the grasp point (palm frame)

# palm-down, fingers pointing away from the robot (+x): palm frame == world frame
PALM_TARGET_R = np.eye(3)
IK_ITERS = 6
IK_DAMPING = 1e-3
IK_NULLSPACE_GAIN = 0.05

OBS_DIM = 4 + 13 * N_OBJECTS + 9      # privileged state vector, NOT for the policy
ACT_DIM = 4
PROPRIO_DIM = 8

# camera images given to the policy: name -> (height, width)
IMG_SIZES = {"top": (96, 96), "front": (64, 96), "wrist": (64, 64)}


def _bin_xml(color):
    h, t, wh = BIN_HALF, BIN_WALL_T, BIN_WALL_H
    rgba = " ".join(str(c) for c in COLOR_RGBA[color][:3]) + " 1"
    walls = [(0, h + t, h + 2 * t, t), (0, -(h + t), h + 2 * t, t),
             (h + t, 0, t, h + 2 * t), (-(h + t), 0, t, h + 2 * t)]
    geoms = "\n".join(
        f'      <geom type="box" pos="{x} {y} {wh / 2}" size="{sx} {sy} {wh / 2}" rgba="{rgba}"/>'
        for x, y, sx, sy in walls)
    return f"""
    <body name="bin_{color}" mocap="true">
      <geom type="box" pos="0 0 0.003" size="{h + 2 * t} {h + 2 * t} 0.003" rgba="{rgba}"/>
{geoms}
    </body>"""


def _object_xml(shape):
    size = {"box": f"{BOX_HALF} {BOX_HALF} {BOX_HALF}",
            "cylinder": f"{CYL_RADIUS} {CYL_HALF_LEN}",
            "sphere": f"{SPHERE_RADIUS}"}[shape]
    return f"""
    <body name="obj_{shape}" pos="0 0 {SHAPE_REST_Z[shape]}">
      <freejoint name="obj_{shape}"/>
      <geom name="obj_{shape}" type="{shape}" size="{size}" mass="0.05"
            friction="1.5 0.02 0.001" condim="6" rgba="1 1 1 1"/>
    </body>"""


SCENE_XML = f"""
<mujoco model="color_sort_panda_leap">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="{SIM_DT}" gravity="0 0 -9.81" integrator="implicitfast"
          cone="elliptic" impratio="10"/>

  <visual>
    <global offwidth="640" offheight="480"/>
  </visual>

  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1=".85 .85 .85" rgb2=".75 .75 .75"
             width="256" height="256"/>
    <material name="table" texture="grid" texrepeat="8 8"/>
  </asset>

  <worldbody>
    <light pos="0 0 1.5" dir="0 0 -1" diffuse=".8 .8 .8"/>
    <light pos="-0.6 0.8 1.2" dir="0.4 -0.6 -0.7" diffuse=".3 .3 .3"/>
    <camera name="front" pos="0.75 0 0.55" xyaxes="0 1 0 -0.55 0 0.83" fovy="32"/>
    <!-- overhead: image up = -x (towards the robot), image right = +y -->
    <camera name="top" pos="0 0 0.85" xyaxes="0 1 0 -1 0 0" fovy="40"/>

    <!-- table top is the plane z = 0 -->
    <geom name="table" type="plane" size="0.8 0.45 0.01" material="table"/>
{"".join(_bin_xml(c) for c in COLORS)}
{"".join(_object_xml(s) for s in SHAPES)}
  </worldbody>
</mujoco>
"""


def _load_spec(path):
    """Load a Menagerie model with absolute mesh paths so it can be attached elsewhere."""
    spec = mujoco.MjSpec.from_file(path)
    mesh_dir = os.path.join(os.path.dirname(path), spec.meshdir)
    for mesh in spec.meshes:
        mesh.file = os.path.join(mesh_dir, mesh.file)
    spec.meshdir = ""
    return spec


def solve_pinch_synergy():
    """Hand joint keyframes (len(PINCH_GAPS), 16) for the pinch synergy, from
    fingertip IK on the stand-alone LEAP model (palm frame), warm-started open -> closed."""
    m = mujoco.MjSpec.from_file(os.path.join(MENAGERIE, "leap_hand", "right_hand.xml")).compile()
    d = mujoco.MjData(m)
    qadr = np.array([m.joint(j.split("/")[1]).qposadr[0] for j in HAND_JOINTS])
    lo, hi = m.jnt_range[:, 0], m.jnt_range[:, 1]
    palm, P = m.body("palm").id, np.array(PINCH_POINT)
    tips = {"if_tip": [0, PINCH_SPREAD / 2, 0], "mf_tip": [0, -PINCH_SPREAD / 2, 0], "th_tip": None}
    ring = [m.joint(j).qposadr[0] for j in ("rf_mcp", "rf_rot", "rf_pip", "rf_dip")]
    q = np.zeros(m.nq)
    q[m.joint("th_cmc").qposadr[0]] = 1.0
    keyframes = []
    for gap in PINCH_GAPS:
        targets = {g: P + ([gap / 2, *off[1:]] if off else [-gap / 2, 0, 0]) for g, off in tips.items()}
        for _ in range(300):
            d.qpos[:] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            R, o = d.xmat[palm].reshape(3, 3), d.xpos[palm]
            Js, es = [], []
            for g, t in targets.items():
                jp = np.zeros((3, m.nv))
                mujoco.mj_jacGeom(m, d, jp, None, m.geom(g).id)
                Js.append(R.T @ jp)
                es.append(t - R.T @ (d.geom(g).xpos - o))
            J, e = np.vstack(Js), np.concatenate(es)
            q = np.clip(q + 0.5 * J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(len(e)), e), lo, hi)
            q[ring] = 0.0
        keyframes.append(q[qadr].copy())
    return np.array(keyframes)


def hand_pose(synergy, gap):
    """Interpolate the synergy keyframes at a fingertip gap; extrapolates past the ends."""
    gaps = PINCH_GAPS
    k = int(np.clip(np.searchsorted(-gaps, -gap) - 1, 0, len(gaps) - 2))   # gaps are decreasing
    t = (gap - gaps[k]) / (gaps[k + 1] - gaps[k])
    return synergy[k] + t * (synergy[k + 1] - synergy[k])


def build_model():
    """Scene (table, bins, objects) + Panda on the table edge + LEAP hand on the flange."""
    for sub in ("franka_emika_panda", "leap_hand"):
        if not os.path.isdir(os.path.join(MENAGERIE, sub)):
            raise FileNotFoundError(f"missing {MENAGERIE}/{sub}; see assets/README.md to download it")

    scene = mujoco.MjSpec.from_string(SCENE_XML)
    panda = _load_spec(os.path.join(MENAGERIE, "franka_emika_panda", "panda_nohand.xml"))
    hand = _load_spec(os.path.join(MENAGERIE, "leap_hand", "right_hand.xml"))

    # Mount the palm's back face on the flange, centered on the flange axis. The
    # palm is flipped (palm normal = flange +z), as in the Menagerie file.
    palm = hand.find_body("palm")
    palm.pos = [0.05, -0.035, 0.042]
    palm.quat = [0, 1, 0, 0]
    palm.add_site(name="grasp", pos=list(PINCH_POINT), size=[0.006, 0, 0], rgba=[1, 1, 0, 0.0])
    # wrist camera rigidly attached to the hand: looks at the grasp point from the
    # side, so the object between the fingers (and its color) stays visible
    cam_pos = np.array(PINCH_POINT) + np.array(WRIST_CAM_OFFSET)
    fwd = -np.array(WRIST_CAM_OFFSET) / np.linalg.norm(WRIST_CAM_OFFSET)
    up = np.array([0.0, 0.0, 1.0]) - fwd[2] * fwd
    up /= np.linalg.norm(up)
    palm.add_camera(name="wrist", pos=list(cam_pos), xyaxes=list(np.cross(fwd, up)) + list(up), fovy=70)

    scene.worldbody.add_frame(pos=list(BASE_POS)).attach_body(panda.find_body("link0"), "panda/", "")
    flange = scene.find_body("panda/attachment")
    flange.add_geom(name="hand_mount", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.035, 0.015, 0],
                    pos=[0, 0, 0.015], rgba=[0.15, 0.15, 0.15, 1], contype=0, conaffinity=0)
    flange.add_frame().attach_body(palm, "leap/", "")

    # gravity compensation on the robot, so the joint servos only have to track
    for body in scene.bodies:
        if body.name.startswith(("panda/", "leap/")):
            body.gravcomp = 1.0
    return scene.compile()


class ColorSortEnv:
    def __init__(self, seed=None):
        self.model = build_model()
        self.data = mujoco.MjData(self.model)
        self._ik_data = mujoco.MjData(self.model)     # scratch copy for IK
        self.rng = np.random.default_rng(seed)
        self.synergy = solve_pinch_synergy()
        self.hand_open = hand_pose(self.synergy, GAP_OPEN)
        self.hand_closed = hand_pose(self.synergy, GAP_CLOSED)

        m = self.model
        jnt = lambda name: m.joint(name)
        body = lambda name: m.body(name).id

        self._grasp_site = m.site("leap/grasp").id
        self._palm_body = body("leap/palm")
        self._arm_qadr = np.array([jnt(j).qposadr[0] for j in ARM_JOINTS])
        self._arm_dofadr = np.array([jnt(j).dofadr[0] for j in ARM_JOINTS])
        self._arm_range = np.array([jnt(j).range for j in ARM_JOINTS])
        self._hand_qadr = np.array([jnt(j).qposadr[0] for j in HAND_JOINTS])
        self._arm_act = np.array([m.actuator(f"panda/actuator{i}").id for i in range(1, 8)])
        self._hand_act = np.array([m.actuator(j + "_act").id for j in HAND_JOINTS])

        self._shape_body = {s: body(f"obj_{s}") for s in SHAPES}
        self._shape_qadr = {s: jnt(f"obj_{s}").qposadr[0] for s in SHAPES}
        self._shape_geom = {s: m.geom(f"obj_{s}").id for s in SHAPES}
        self._bin_mocap = {c: m.body_mocapid[body(f"bin_{c}")] for c in COLORS}
        hand_bodies = {i for i in range(m.nbody) if m.body(i).name.startswith("leap/")}
        self._hand_geoms = {g for g in range(m.ngeom) if m.geom_bodyid[g] in hand_bodies}

        # per-episode layout, filled in by reset()
        self.obj_shapes = list(SHAPES)            # shape of each object slot
        self.obj_colors = ["red"] * N_OBJECTS     # color of each object slot
        self.bin_pos = {c: BIN_SLOTS[i].copy() for i, c in enumerate(COLORS)}
        self.ee_cmd = np.zeros(3)
        self.arm_cmd = ARM_HOME.copy()
        self.grip_level = 0.0
        self.steps = 0
        self._renderers = {}

    # ------------------------------------------------------------------ API
    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        mujoco.mj_resetData(self.model, self.data)

        self.obj_shapes = [SHAPES[i] for i in self.rng.permutation(len(SHAPES))]
        self.obj_colors = [COLORS[i] for i in self.rng.integers(len(COLORS), size=N_OBJECTS)]
        for c, slot in zip(COLORS, self.rng.permutation(len(BIN_SLOTS))):
            self.bin_pos[c] = BIN_SLOTS[slot].copy()
            self.data.mocap_pos[self._bin_mocap[c]] = self.bin_pos[c]

        xy = []
        while len(xy) < N_OBJECTS:
            p = self.rng.uniform(OBJ_SPAWN_LO, OBJ_SPAWN_HI)
            if all(np.linalg.norm(p - q) > MIN_OBJ_DIST for q in xy):
                xy.append(p)

        q = self.data.qpos
        for shape, color, p in zip(self.obj_shapes, self.obj_colors, xy):
            adr = self._shape_qadr[shape]
            q[adr:adr + 3] = [*p, SHAPE_REST_Z[shape]]
            q[adr + 3:adr + 7] = [1, 0, 0, 0]
            self.model.geom_rgba[self._shape_geom[shape]] = COLOR_RGBA[color]

        # start the arm at the IK solution for the start pose (solved from home)
        self.ee_cmd = np.array([-0.1, 0.0, 0.18])
        self.arm_cmd = ARM_HOME.copy()
        for _ in range(10):
            self.arm_cmd = self._solve_ik(self.ee_cmd, self.arm_cmd)
        q[self._arm_qadr] = self.arm_cmd
        self.grip_level = 0.0
        q[self._hand_qadr] = self.hand_open

        self._apply_ctrl()
        mujoco.mj_forward(self.model, self.data)
        self.steps = 0
        return self._obs()

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        self.ee_cmd = np.clip(self.ee_cmd + action[:3] * MAX_STEP, WORKSPACE_LO, WORKSPACE_HI)
        self.arm_cmd = self._solve_ik(self.ee_cmd, self.arm_cmd)
        grip_target = 1.0 if action[3] > 0 else 0.0
        self.grip_level += np.clip(grip_target - self.grip_level, -GRIP_RATE, GRIP_RATE)
        self._apply_ctrl()
        mujoco.mj_step(self.model, self.data, nstep=N_SUBSTEPS)
        self.steps += 1

        bins = [self.bin_of(i) for i in range(N_OBJECTS)]
        all_binned = all(b is not None for b in bins)
        success = all(b == c for b, c in zip(bins, self.obj_colors))
        done = all_binned or self.steps >= MAX_EPISODE_STEPS
        n_correct = sum(b == c for b, c in zip(bins, self.obj_colors))
        return self._obs(), float(success), done, {"success": success, "n_correct": n_correct}

    def bin_of(self, i):
        """Color of the bin object slot i is in (or dropping into), or None.
        Objects can stack, so this checks footprint + not held, not wall height."""
        p = self.obj_pos(i)
        if p[2] > BIN_FILL_H or self.is_held(i):
            return None
        for c, b in self.bin_pos.items():
            if np.all(np.abs(p[:2] - b[:2]) < BIN_HALF):
                return c
        return None

    def is_held(self, i):
        """True if object slot i is touching any part of the hand."""
        g = self._shape_geom[self.obj_shapes[i]]
        for c in self.data.contact[:self.data.ncon]:
            if (c.geom1 == g and c.geom2 in self._hand_geoms) or \
               (c.geom2 == g and c.geom1 in self._hand_geoms):
                return True
        return False

    # ------------------------------------------------------------ policy inputs
    def render_images(self):
        """RGB uint8 images from every camera in IMG_SIZES (what the policy sees)."""
        out = {}
        for name, (h, w) in IMG_SIZES.items():
            if name not in self._renderers:
                self._renderers[name] = mujoco.Renderer(self.model, h, w)
            r = self._renderers[name]
            r.update_scene(self.data, camera="leap/wrist" if name == "wrist" else name)
            out[name] = r.render().copy()
        return out

    def proprio(self):
        """Robot's own state only: grasp point, commanded grasp point, grip level, measured closure."""
        return np.concatenate([self.ee_pos, self.ee_cmd, [self.grip_level, self.hand_closure]]).astype(np.float32)

    # ------------------------------------------------------------ helpers
    @property
    def ee_pos(self):
        """Grasp point: where the thumb meets the index and middle fingers."""
        return self.data.site_xpos[self._grasp_site].copy()

    def obj_pos(self, i):
        return self.data.xpos[self._shape_body[self.obj_shapes[i]]].copy()

    @property
    def joint_pos(self):
        """Arm (7) then hand (16) joint angles, rad."""
        return np.concatenate([self.data.qpos[self._arm_qadr], self.data.qpos[self._hand_qadr]])

    @property
    def hand_closure(self):
        """Measured hand closure along the pinch synergy: 0 = open, 1 = fully closed
        (fingers stop short of 1 when they are wrapped around an object)."""
        q = self.data.qpos[self._hand_qadr]
        span = self.hand_closed - self.hand_open
        return float(np.clip(np.dot(q - self.hand_open, span) / np.dot(span, span), 0.0, 1.0))

    def _solve_ik(self, ee_target, q_init):
        """Damped-least-squares IK for the grasp point position + palm orientation,
        warm-started from q_init, with a weak pull toward the elbow-up home posture."""
        m, d = self.model, self._ik_data
        q = q_init.copy()
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        for _ in range(IK_ITERS):
            d.qpos[self._arm_qadr] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            err_p = ee_target - d.site_xpos[self._grasp_site]
            R = d.xmat[self._palm_body].reshape(3, 3)
            err_r = 0.5 * sum(np.cross(R[:, k], PALM_TARGET_R[:, k]) for k in range(3))
            mujoco.mj_jacSite(m, d, jp, jr, self._grasp_site)
            J = np.vstack([jp[:, self._arm_dofadr], jr[:, self._arm_dofadr]])
            e = np.concatenate([err_p, err_r])
            J_pinv = J.T @ np.linalg.inv(J @ J.T + IK_DAMPING * np.eye(6))
            null = (np.eye(7) - J_pinv @ J) @ (IK_NULLSPACE_GAIN * (ARM_HOME - q))
            q = np.clip(q + J_pinv @ e + null, self._arm_range[:, 0], self._arm_range[:, 1])
        return q

    def _apply_ctrl(self):
        self.data.ctrl[self._arm_act] = self.arm_cmd
        gap = GAP_OPEN + self.grip_level * (GAP_CLOSED - GAP_OPEN)
        self.data.ctrl[self._hand_act] = hand_pose(self.synergy, gap)

    def _obs(self):
        ee = self.ee_pos
        parts = [ee, [self.hand_closure]]
        for i in range(N_OBJECTS):
            p = self.obj_pos(i)
            parts += [p, p - ee,
                      np.eye(len(COLORS))[COLORS.index(self.obj_colors[i])],
                      np.eye(len(SHAPES))[SHAPES.index(self.obj_shapes[i])],
                      [float(self.bin_of(i) is not None)]]
        parts += [self.bin_pos[c] for c in COLORS]
        return np.concatenate(parts).astype(np.float32)
