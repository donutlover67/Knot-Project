"""Rope simulator on PBD physics (`knotbot.sim.pbd`), with the same interface as `RopeSim`.

`SimArmPair` uses this when `config.sim.engine == "pbd"` (the default). MuJoCo is
used here only to render the overhead RGB-D camera: the rope is drawn as one
capsule per segment, placed from the particle positions, in the same scene
(lights, table, camera) as the MuJoCo rope model, so perception sees the same
kind of image.

Grippers: a grasp pins the nearest particle to the gripper. When the arm layer
sets a new gripper target, the pinned particle moves to it linearly over one
control period of substeps, so the rope is pulled smoothly rather than in jumps.
"""

from __future__ import annotations

import mujoco
import numpy as np

from knotbot.config import Config
from knotbot.core.types import CameraModel
from knotbot.sim import rope_model as rm
from knotbot.sim.pbd import PBDRope, min_gap


def _quat_z_to(d: np.ndarray) -> np.ndarray:
    """Unit quaternion (w, x, y, z) rotating +z onto direction d."""
    d = d / max(np.linalg.norm(d), 1e-12)
    z = np.array([0.0, 0.0, 1.0])
    c = float(z @ d)
    if c < -0.999999:
        return np.array([0.0, 1.0, 0.0, 0.0])
    axis = np.cross(z, d)
    q = np.r_[1.0 + c, axis]
    return q / np.linalg.norm(q)


class PBDRopeSim:
    MAX_PENETRATION_FRAC = 0.5  # strands overlapping more than half a diameter -> unhealthy

    def __init__(self, config: Config, initial_centerline: np.ndarray, seed: int = 0):
        self.cfg = config
        rc, sc = config.rope, config.sim
        pts = np.asarray(initial_centerline, float)
        L = float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())
        if abs(L - rc.length) > 0.05 * rc.length:
            raise ValueError(f"initial centerline length {L:.3f} m differs from rope length {rc.length:.3f} m by > 5%")
        self.rope = PBDRope(pts, length=L, radius=rc.radius, mass=rc.mass, spacing=sc.pbd_spacing, h=sc.pbd_timestep,
                            iters=sc.pbd_iterations, mu_table=rc.friction_table, mu_rope=rc.friction_rope,
                            k_bend=sc.pbd_bend, damping=sc.pbd_damping, axial_stiffness=rc.axial_stiffness,
                            grip_stiffness=config.workspace.grip_stiffness)
        self._time = 0.0
        self._mocap = [rm.park_position(config, a).astype(float) for a in (0, 1)]
        self._move = [None, None]  # (start, goal, substeps done) while a pinned gripper moves
        self._per_period = max(1, int(round(config.control.control_period / sc.pbd_timestep)))
        self._camera_model = rm.camera_model(config)
        self._render_model = None
        self._render_data = None
        self._renderer = None

    # ------------------------------------------------------------ physics --
    @property
    def time(self) -> float:
        return self._time

    @property
    def timestep(self) -> float:
        return self.rope.h

    def step(self, n: int = 1) -> None:
        for _ in range(int(n)):
            for a in (0, 1):
                mv = self._move[a]
                if mv is not None and self.rope.pins[a] >= 0:
                    start, goal, k = mv
                    k += 1
                    u = min(1.0, k / self._per_period)
                    self.rope.pin_pos[a] = start + u * (goal - start)
                    self._move[a] = None if u >= 1.0 else (start, goal, k)
            self.rope.substep()
            self._time += self.rope.h

    def settle(self, seconds: float) -> None:
        self.step(int(round(seconds / self.rope.h)))

    def rope_centerline(self) -> np.ndarray:
        return self.rope.x.copy()

    def rope_length(self) -> float:
        return float(np.linalg.norm(np.diff(self.rope.x, axis=0), axis=1).sum())

    def min_nonadjacent_distance(self, min_index_gap: int = 3) -> float:
        return float(min_gap(self.rope.x, int(min_index_gap)))

    def max_penetration(self) -> float:
        return max(0.0, self.cfg.rope.diameter - self.min_nonadjacent_distance(3))

    def is_stable(self) -> bool:
        x = self.rope.x
        if not np.all(np.isfinite(x)):
            return False
        if np.any(np.abs(x[:, :2]) > 2.0) or x[:, 2].min() < 0.0 or x[:, 2].max() > 1.0:
            return False
        return self.max_penetration() <= self.MAX_PENETRATION_FRAC * self.cfg.rope.diameter

    # ----------------------------------------------------------- grippers --
    def gripper_mocap_position(self, arm: int) -> np.ndarray:
        i = self.rope.pins[arm]
        if i >= 0:
            return (self._move[arm][1] if self._move[arm] is not None else self.rope.pin_pos[arm]).copy()
        return self._mocap[arm].copy()

    def set_gripper_mocap(self, arm: int, pos: np.ndarray, quat=None) -> None:
        pos = np.asarray(pos, float).copy()
        self._mocap[arm] = pos
        if self.rope.pins[arm] >= 0:
            self._move[arm] = (self.rope.pin_pos[arm].copy(), pos, 0)

    def is_attached(self, arm: int) -> bool:
        return bool(self.rope.pins[arm] >= 0)

    def held_segment(self, arm: int):
        i = int(self.rope.pins[arm])
        return None if i < 0 else min(i, self.rope.n - 2)

    def held_point(self, arm: int):
        i = int(self.rope.pins[arm])
        return None if i < 0 else self.rope.x[i].copy()

    def point_on_segment(self, k: int, t: float) -> np.ndarray:
        x = self.rope.x
        return x[k] + float(t) * (x[k + 1] - x[k])

    def attach(self, arm: int, segment: int, t: float = 0.0) -> None:
        """Pin the particle nearest to point t along segment `segment` to gripper `arm`."""
        if self.is_attached(arm):
            self.detach(arm)
        idx = int(np.clip(int(segment) + (1 if t >= 0.5 else 0), 0, self.rope.n - 1))
        other = self.rope.pins[1 - arm]
        if idx == other:  # both grippers cannot hold the same particle
            idx = idx + 1 if idx + 1 < self.rope.n else idx - 1
        self.rope.pin(arm, idx)
        self._mocap[arm] = self.rope.x[idx].copy()
        self._move[arm] = None

    def detach(self, arm: int) -> None:
        self.rope.unpin(arm)
        self._move[arm] = None

    def park(self, arm: int) -> None:
        self.set_gripper_mocap(arm, rm.park_position(self.cfg, arm))

    def weld_force(self, arm: int) -> np.ndarray:
        """Force (3,) the rope exerts on gripper `arm`, world frame, N. Zero if not holding."""
        if not self.is_attached(arm):
            return np.zeros(3)
        return self.rope.force[arm].copy()

    # ------------------------------------------------------------- camera --
    def camera_model(self) -> CameraModel:
        return self._camera_model

    def _scene_xml(self) -> str:
        rc, tc, cc = self.cfg.rope, self.cfg.table, self.cfg.camera
        hx, hy = tc.half_size
        half = 0.5 * self.rope.l0
        bodies = "".join(
            f'<body name="seg{k}" mocap="true"><geom type="capsule" size="{rc.radius} {half}" '
            f'rgba="{rm._fmt(rc.color_rgba)}" contype="0" conaffinity="0"/></body>' for k in range(self.rope.n - 1))
        return f"""<mujoco model="knotbot_pbd_render">
  <visual>
    <global offwidth="{max(cc.width_px, 640)}" offheight="{max(cc.height_px, 480)}"/>
    <map znear="0.05" zfar="5"/>
    <headlight ambient="0.28 0.28 0.28" diffuse="0.10 0.10 0.10" specular="0 0 0"/>
  </visual>
  <statistic extent="1" center="0 0 0"/>
  <worldbody>
    <light name="key" pos="0.3 -0.3 2.0" dir="-0.15 0.15 -1" directional="true"
           diffuse="0.40 0.40 0.40" specular="0.03 0.03 0.03" castshadow="false"/>
    <light name="fill" pos="-0.4 0.4 2.0" dir="0.2 -0.2 -1" directional="true"
           diffuse="0.12 0.12 0.12" specular="0 0 0" castshadow="false"/>
    <geom name="table" type="plane" size="{hx} {hy} 0.01" rgba="{rm._fmt(tc.color_rgba)}"/>
    <camera name="{rm.CAMERA_NAME}" pos="0 0 {cc.height}" xyaxes="1 0 0 0 1 0" fovy="{cc.fovy_deg}"/>
    {bodies}
    <body name="gripper0" mocap="true"><geom type="sphere" size="0.008" rgba="1 0.45 0 1" group="{rm.GRIPPER_GROUP}"
      contype="0" conaffinity="0"/></body>
    <body name="gripper1" mocap="true"><geom type="sphere" size="0.008" rgba="1 0.45 0 1" group="{rm.GRIPPER_GROUP}"
      contype="0" conaffinity="0"/></body>
  </worldbody>
</mujoco>"""

    def _update_render_scene(self) -> None:
        if self._render_model is None:
            self._render_model = mujoco.MjModel.from_xml_string(self._scene_xml())
            self._render_data = mujoco.MjData(self._render_model)
        x = self.rope.x
        d = self._render_data
        for k in range(self.rope.n - 1):
            d.mocap_pos[k] = 0.5 * (x[k] + x[k + 1])
            d.mocap_quat[k] = _quat_z_to(x[k + 1] - x[k])
        for a in (0, 1):  # gripper markers (hidden from the robot's camera, shown in debug views)
            d.mocap_pos[self.rope.n - 1 + a] = (self.held_point(a) if self.is_attached(a)
                                                else self.gripper_mocap_position(a))
        mujoco.mj_forward(self._render_model, d)

    def render_view(self, lookat, distance: float, elevation: float, azimuth: float,
                    width: int = 480, height: int = 360, show_grippers: bool = True) -> np.ndarray:
        """RGB image from a free camera, for visualisation (not what the robot sees)."""
        self._update_render_scene()
        r = mujoco.Renderer(self._render_model, height, width)
        try:
            cam = mujoco.MjvCamera()
            cam.lookat[:] = lookat
            cam.distance, cam.elevation, cam.azimuth = distance, elevation, azimuth
            opt = mujoco.MjvOption()
            opt.geomgroup[rm.GRIPPER_GROUP] = 1 if show_grippers else 0
            r.update_scene(self._render_data, camera=cam, scene_option=opt)
            return r.render().copy()
        finally:
            r.close()

    def render_rgbd(self) -> tuple[np.ndarray, np.ndarray]:
        """Noise-free (rgb uint8 HxWx3, depth float32 HxW in meters along the optical axis)."""
        self._update_render_scene()
        if self._renderer is None:
            c = self.cfg.camera
            self._renderer = mujoco.Renderer(self._render_model, c.height_px, c.width_px)
        r = self._renderer
        opt = mujoco.MjvOption()
        opt.geomgroup[rm.GRIPPER_GROUP] = 0  # the robot's camera never sees the gripper markers
        r.update_scene(self._render_data, camera=rm.CAMERA_NAME, scene_option=opt)
        rgb = r.render().copy()
        r.enable_depth_rendering()
        r.update_scene(self._render_data, camera=rm.CAMERA_NAME, scene_option=opt)
        depth = r.render().astype(np.float32).copy()
        r.disable_depth_rendering()
        return rgb, depth

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def make_sim(config: Config, initial_centerline: np.ndarray, seed: int = 0):
    """The rope simulator selected by `config.sim.engine`."""
    if config.sim.engine == "pbd":
        return PBDRopeSim(config, initial_centerline, seed=seed)
    if config.sim.engine == "mujoco":
        from knotbot.sim.simulator import RopeSim

        return RopeSim(config, initial_centerline, seed=seed)
    raise ValueError(f"unknown sim engine {config.sim.engine!r}")
