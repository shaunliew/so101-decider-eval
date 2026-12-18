"""Scripted SO-101 skills for the decision eval: top-down pick of a cube, place in the box.

The skills are the "fast controller" layer (no AI): they read true object poses from the MuJoCo
state and move the arm with inverse kinematics. The decision models only choose which skill to run.
Actions go through SO101Env.step in its units (joint degrees, gripper 0-100), one step = 1/30 s.
"""

import mujoco
import numpy as np

ARM = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
SITE = "gripperframe"  # between the fingertips; its x-axis is the approach direction
COLORS = ("red", "green", "blue", "yellow")
GRIP_OPEN, GRIP_CLOSED = 45.0, 0.0
SPEED_DEG_S = 90.0  # max joint speed for scripted moves (SO-101 servos manage well over this)
HOVER, GRASP_Z, CARRY_Z, DROP_Z = 0.09, 0.012, 0.11, 0.075  # gripper-site heights (m)
SLOT = 0.022  # box quarter centres, +-2.2 cm from the box centre (inner half-width 4.5 cm)
PLACE_ORI_W = 0.05  # over the box, reach the spot even if the gripper must tilt
DOWN = np.array([0.0, 0.0, -1.0])


class Skills:
    def __init__(self, env) -> None:
        self.env = env
        w = env._world
        self.m, self.d = w.model, w.data
        self.ik_data = mujoco.MjData(self.m)
        self.site = self.m.site(SITE).id
        self.dof = np.array([self.m.joint(j).dofadr[0] for j in ARM])
        self.qadr = np.array([self.m.joint(j).qposadr[0] for j in ARM])
        self.lo = self.m.jnt_range[[self.m.joint(j).id for j in ARM], 0]
        self.hi = self.m.jnt_range[[self.m.joint(j).id for j in ARM], 1]
        self.steps = 0
        self.on_step = None  # optional callback(skills) after every env step, for runtime perturbations
        self.last_obs = None
        self.grip = float(env._world.joint_state()[5])

    # ---------- state ----------
    def pos(self, body: str) -> np.ndarray:
        return self.d.xpos[self.m.body(body).id].copy()

    def yaw(self, body: str) -> float:
        r = self.d.xmat[self.m.body(body).id].reshape(3, 3)
        return float(np.arctan2(r[1, 0], r[0, 0]))

    def arm_deg(self) -> np.ndarray:
        return self.env._world.joint_state()[:5].astype(np.float64)

    # ---------- inverse kinematics ----------
    def ik(self, target: np.ndarray, yaw: float, q0_deg: np.ndarray, ori_w: float = 0.3) -> tuple[np.ndarray, float]:
        """Joint degrees putting the gripper site at target, pointing down, jaws turned to yaw."""
        d = self.ik_data
        d.qpos[:] = self.d.qpos
        q = np.deg2rad(q0_deg)
        best = None
        pan = np.arctan2(target[1], target[0])
        starts = [q, np.array([pan, 0.0, 0.0, 1.4, q[4]]), np.array([pan, 0.6, -0.6, 1.4, q[4]])]
        for q_start, k in ((qs, k) for qs in starts for k in range(4)):
            yaw_try = yaw + k * np.pi / 2  # a cube looks the same every 90 deg
            q_i = np.clip(q_start.copy(), self.lo, self.hi)
            y_axis = np.array([np.cos(yaw_try), np.sin(yaw_try), 0.0])
            r_t = np.column_stack([DOWN, y_axis, np.cross(DOWN, y_axis)])
            for _ in range(200):
                d.qpos[self.qadr] = q_i
                mujoco.mj_kinematics(self.m, d)
                mujoco.mj_comPos(self.m, d)
                p = d.site_xpos[self.site]
                r = d.site_xmat[self.site].reshape(3, 3)
                e_p = target - p
                e_r = 0.5 * sum(np.cross(r[:, i], r_t[:, i]) for i in range(3))
                err = np.concatenate([e_p, ori_w * e_r])
                if np.linalg.norm(e_p) < 1e-3 and np.linalg.norm(e_r) < 2e-2:
                    break
                jp, jr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
                mujoco.mj_jacSite(self.m, d, jp, jr, self.site)
                j = np.vstack([jp[:, self.dof], ori_w * jr[:, self.dof]])
                dq = j.T @ np.linalg.solve(j @ j.T + 1e-4 * np.eye(6), err)
                q_i = np.clip(q_i + np.clip(dq, -0.2, 0.2), self.lo, self.hi)
            cost = np.linalg.norm(e_p) * 50 + np.linalg.norm(e_r) + 0.05 * np.abs(q_i[4] - q[4])
            if best is None or cost < best[1]:
                best = (q_i, cost, np.linalg.norm(e_p))
        return np.rad2deg(best[0]), float(best[2])

    # ---------- motion ----------
    def _step(self, arm_deg: np.ndarray) -> None:
        action = np.append(arm_deg, self.grip).astype(np.float32)
        self.last_obs, _, _, _, self.info = self.env.step(action)
        self.steps += 1
        if self.on_step:
            self.on_step(self)

    def move_joints(self, goal_deg: np.ndarray) -> None:
        start = self.arm_deg()
        n = max(3, int(np.ceil(np.max(np.abs(goal_deg - start)) / SPEED_DEG_S * 30)))
        for t in np.linspace(0, 1, n + 1)[1:]:
            s = t * t * (3 - 2 * t)  # smoothstep: gentle start and stop
            self._step(start + s * (goal_deg - start))
        for _ in range(4):
            self._step(goal_deg)

    def move_to(self, target: np.ndarray, yaw: float, ori_w: float = 0.3) -> float:
        goal, err = self.ik(target, yaw, self.arm_deg(), ori_w)
        self.move_joints(goal)
        return err

    def gripper(self, value: float, steps: int = 12) -> None:
        self.grip = value
        hold = self.arm_deg()
        for _ in range(steps):
            self._step(hold)

    def hold(self, steps: int) -> None:
        h = self.arm_deg()
        for _ in range(steps):
            self._step(h)

    # ---------- skills ----------
    def pick(self, color: str) -> None:
        c, yaw = self.pos(f"{color}_cube"), self.yaw(f"{color}_cube")
        self.gripper(GRIP_OPEN, 6)
        self.move_to(np.array([c[0], c[1], HOVER]), yaw)
        self.move_to(np.array([c[0], c[1], GRASP_Z]), yaw)
        self.gripper(GRIP_CLOSED, 15)
        self.move_to(np.array([c[0], c[1], CARRY_Z]), yaw)

    def free_spot(self) -> np.ndarray:
        """Centre of the box quarter farthest from cubes already in it (stacking topples cubes)."""
        b, yaw = self.pos("box"), self.yaw("box")
        rot = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
        spots = [b[:2] + rot @ np.array([sx, sy]) * SLOT for sx in (-1, 1) for sy in (-1, 1)]
        held = self.held()
        others = [self.pos(f"{c}_cube")[:2] for c in COLORS if c != held and self.in_box(c)]
        q = self.arm_deg()

        def score(sp: np.ndarray) -> float:
            free = min((np.linalg.norm(sp - o) for o in others), default=1.0) > 0.03
            reach = self.ik(np.array([sp[0], sp[1], DROP_Z]), yaw, q, PLACE_ORI_W)[1]
            return reach + (0 if free else 1.0)

        return min(spots, key=score)

    def in_box(self, color: str) -> bool:
        b, r = self.pos("box"), self.d.xmat[self.m.body("box").id].reshape(3, 3)
        local = (self.pos(f"{color}_cube") - b) @ r
        return bool(np.all(np.abs(local[:2]) < 0.045) and local[2] < 0.06)

    def held(self) -> str | None:
        """Cube between the fingertips and off the table, if any."""
        tip = self.d.site_xpos[self.site]
        for c in COLORS:
            p = self.pos(f"{c}_cube")
            if np.linalg.norm(p - tip) < 0.035 and p[2] > 0.03:
                return c
        return None

    def place_in_box(self) -> None:
        xy, yaw = self.free_spot(), self.yaw("box")
        self.move_to(np.array([xy[0], xy[1], CARRY_Z]), yaw, PLACE_ORI_W)
        self.move_to(np.array([xy[0], xy[1], DROP_Z]), yaw, PLACE_ORI_W)
        self.gripper(GRIP_OPEN, 10)
        self.move_to(np.array([xy[0], xy[1], CARRY_Z]), yaw, PLACE_ORI_W)

    def pick_and_place(self, color: str) -> None:
        self.pick(color)
        self.place_in_box()

    def home(self, home_deg: np.ndarray) -> None:
        self.move_joints(np.asarray(home_deg[:5], np.float64))
