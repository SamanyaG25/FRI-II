"""
Scripted color-sorting expert. Stands in for the human teleoperator: it
produces the demonstrations the behavior cloning policy learns from.

For each object slot in order:
    approach above object -> descend -> close -> lift -> carry above the bin
    of the object's color -> lower -> open (drop) -> rise -> next object
"""

import numpy as np

from color_sort_env import BIN_WALL_H, MAX_STEP, N_OBJECTS, TIP_DROP

HOVER_Z = 0.16
MIN_GRASP_Z = TIP_DROP + 0.005   # keeps the fingertip pads just off the table
DROP_Z = BIN_WALL_H + 0.06     # release height, carried object clears the bin walls
CLOSE_STEPS = 16
OPEN_STEPS = 6
POS_TOL = 0.008
GRASP_TOL = 0.004            # tighter centering before closing, so all fingers touch together


class ScriptedExpert:
    def __init__(self):
        self.reset()

    def reset(self):
        self.idx = 0
        self.phase = "approach"
        self.timer = 0

    def act(self, env):
        # skip objects that are already in a bin (e.g. knocked in by accident)
        while self.idx < N_OBJECTS and self.phase == "approach" and env.bin_of(self.idx) is not None:
            self.idx += 1

        ee = env.ee_pos
        if self.idx >= N_OBJECTS:
            return np.array([0, 0, 0, -1], dtype=np.float32)

        obj = env.obj_pos(self.idx)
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
                self.phase = "lift"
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
                self.idx, self.phase = self.idx + 1, "approach"

        # steer the commanded target (not the measured ee) so it settles on the goal
        # instead of oscillating around it while the servos lag behind
        delta = np.clip((goal - env.ee_cmd) / MAX_STEP, -1.0, 1.0)
        return np.array([*delta, grip], dtype=np.float32)
