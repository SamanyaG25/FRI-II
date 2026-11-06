"""
Scripted color-sorting expert. Stands in for the human teleoperator: it
produces the demonstrations the behavior cloning policy learns from.

Objects are handled leftmost first (smallest y), a rule that can be read off the
camera images, so an image-only policy can imitate it. For each object:
    approach above object -> descend -> close -> lift -> carry above the bin
    of the object's color -> lower -> open (drop) -> rise -> next object

Recovery: if the object is no longer in the hand during close/lift/carry/lower
(dropped, slipped, knocked away), the expert opens the hand and goes back to
approach it again, wherever it ended up. This is what makes demos with injected
drops (collect_demos.py) and DAgger relabeling (dagger.py) teach re-grasping.

NOTE: the expert reads object poses from the simulator. That is fine for producing
action labels (it stands in for a human teleoperator), but the learned policy never
sees them: it only gets camera images and the robot's proprioception.
"""

import numpy as np

from color_sort_env import BIN_WALL_H, MAX_STEP, N_OBJECTS, TIP_DROP

HOVER_Z = 0.16
MIN_GRASP_Z = TIP_DROP + 0.005   # keeps the fingertip pads just off the table
DROP_Z = BIN_WALL_H + 0.06     # release height, carried object clears the bin walls
CLOSE_STEPS = 16
OPEN_STEPS = 6
LOST_DIST = 0.06             # object farther than this from the grasp point = not in the hand
POS_TOL = 0.008
GRASP_TOL = 0.004            # tighter centering before closing, so all fingers touch together


class ScriptedExpert:
    def __init__(self):
        self.reset()

    def reset(self):
        self.idx = None
        self.phase = "approach"
        self.timer = 0
        self.regrasps = 0       # how many times an object was lost and re-approached

    def _pick_target(self, env):
        """Leftmost (smallest y) object that is not already in a bin, or None."""
        todo = [i for i in range(N_OBJECTS) if env.bin_of(i) is None]
        return min(todo, key=lambda i: env.obj_pos(i)[1]) if todo else None

    def act(self, env):
        # (re)pick a target while approaching; an object already in a bin is never picked
        if self.phase == "approach" and (self.idx is None or env.bin_of(self.idx) is not None):
            self.idx = self._pick_target(env)

        ee = env.ee_pos
        if self.idx is None:
            return np.array([0, 0, 0, -1], dtype=np.float32)

        obj = env.obj_pos(self.idx)
        # object lost while holding (or trying to hold) it: go and get it again
        if self.phase in ("lift", "carry", "lower") or (self.phase == "close" and self.timer >= CLOSE_STEPS):
            if np.linalg.norm(obj - ee) > LOST_DIST:
                self.phase = "approach"
                self.regrasps += 1
        bin_xy = env.bin_pos[env.obj_colors[self.idx]][:2]
        grip = -1.0

        if self.phase == "approach":
            goal = np.array([obj[0], obj[1], HOVER_Z])
            if np.linalg.norm(goal - ee) < POS_TOL:
                self.phase = "descend"
        if self.phase == "descend":
            goal = np.array([obj[0], obj[1], max(obj[2], MIN_GRASP_Z)])
            if np.linalg.norm(goal - ee) < GRASP_TOL:
                self.phase, self.timer = "close", 0
        if self.phase == "close":
            goal, grip = env.ee_cmd.copy(), 1.0
            self.timer += 1
            if self.timer >= CLOSE_STEPS:
                self.phase = "lift" if np.linalg.norm(obj - ee) <= LOST_DIST else "approach"
                self.regrasps += self.phase == "approach"
        if self.phase == "lift":
            goal, grip = np.array([*env.ee_cmd[:2], HOVER_Z]), 1.0
            if abs(HOVER_Z - ee[2]) < POS_TOL:
                self.phase = "carry"
        if self.phase == "carry":
            goal, grip = np.array([*bin_xy, HOVER_Z]), 1.0
            if np.linalg.norm(goal - ee) < POS_TOL:
                self.phase = "lower"
        if self.phase == "lower":
            goal, grip = np.array([*bin_xy, DROP_Z]), 1.0
            if np.linalg.norm(goal - ee) < POS_TOL:
                self.phase, self.timer = "release", 0
        if self.phase == "release":
            goal, grip = env.ee_cmd.copy(), -1.0
            self.timer += 1
            if self.timer >= OPEN_STEPS:
                self.phase = "rise"
        if self.phase == "rise":
            goal = np.array([*env.ee_cmd[:2], HOVER_Z])
            if abs(HOVER_Z - ee[2]) < POS_TOL:
                self.idx, self.phase = None, "approach"

        # steer the commanded target (not the measured ee) so it settles on the goal
        # instead of oscillating around it while the servos lag behind
        delta = np.clip((goal - env.ee_cmd) / MAX_STEP, -1.0, 1.0)
        return np.array([*delta, grip], dtype=np.float32)
