"""MuJoCo rope simulator: physics, ground truth, grasp welds and RGB-D rendering.

Simulation is a development tool, not proof that a method works on the real
rope. See the module docstring of `rope_model.py` for how the scene is built.
"""

from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "osmesa")
os.environ.setdefault("PYOPENGL_PLATFORM", os.environ["MUJOCO_GL"])

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from knotbot.config import Config  # noqa: E402
from knotbot.core.types import CameraModel  # noqa: E402
from knotbot.sim import rope_model as rm  # noqa: E402


def segment_distances(P0: np.ndarray, P1: np.ndarray, Q0: np.ndarray, Q1: np.ndarray) -> np.ndarray:
    """Closest distance between 3D segments P0-P1 and Q0-Q1 (vectorised, shapes (K,3))."""
    d1 = P1 - P0
    d2 = Q1 - Q0
    r = P0 - Q0
    a = np.einsum("ij,ij->i", d1, d1)
    e = np.einsum("ij,ij->i", d2, d2)
    f = np.einsum("ij,ij->i", d2, r)
    c = np.einsum("ij,ij->i", d1, r)
    b = np.einsum("ij,ij->i", d1, d2)
    denom = a * e - b * b
    eps = 1e-12
    s = np.where(denom > eps, np.clip((b * f - c * e) / np.maximum(denom, eps), 0.0, 1.0), 0.0)
    t = (b * s + f) / np.maximum(e, eps)
    # Clamp t and recompute s where needed.
    t0 = t < 0
    t1 = t > 1
    t = np.clip(t, 0.0, 1.0)
    s = np.where(t0, np.clip(-c / np.maximum(a, eps), 0.0, 1.0), s)
    s = np.where(t1, np.clip((b - c) / np.maximum(a, eps), 0.0, 1.0), s)
    diff = (P0 + d1 * s[:, None]) - (Q0 + d2 * t[:, None])
    return np.linalg.norm(diff, axis=1)


def closest_point_on_segments_xy(V: np.ndarray, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For each segment of polyline V (N+1,3): parameter t in [0,1], xy distance, 3D point."""
    A = V[:-1]
    B = V[1:]
    d = (B - A)[:, :2]
    w = np.asarray(xy, dtype=float)[:2] - A[:, :2]
    dd = np.maximum(np.einsum("ij,ij->i", d, d), 1e-15)
    t = np.clip(np.einsum("ij,ij->i", w, d) / dd, 0.0, 1.0)
    pts = A + (B - A) * t[:, None]
    dist = np.linalg.norm(pts[:, :2] - np.asarray(xy, dtype=float)[:2], axis=1)
    return t, dist, pts


class RopeSim:
    """A rope lying on a table, two mocap grippers and an overhead RGB-D camera.

    Parameters
    ----------
    config: Config
    initial_centerline: (M,3) ordered polyline (end A -> end B), resampled to
        rope.n_segments+1 vertices of total length rope.length (see
        rope_model.prepare_centerline).
    seed: only used by callers that need randomness tied to this sim; the
        physics itself is deterministic.
    """

    MAX_LIN_SPEED = 5.0  # m/s, above this the sim is considered unstable
    # Contacts are soft: a pinched strand can transiently sink ~30% of a diameter
    # into another without passing through. Above half a diameter we call it a fault.
    MAX_PENETRATION_FRAC = 0.5

    def __init__(self, config: Config, initial_centerline: np.ndarray, seed: int = 0):
        self.cfg = config
        self.seed = seed
        built = rm.build_model(config, initial_centerline)
        self.model: mujoco.MjModel = built.model
        self.xml = built.xml
        self.initial_vertices = built.vertices0
        self.data = mujoco.MjData(self.model)
        m = self.model
        n = config.rope.n_segments
        self.n_segments = n
        self.rope_body_ids = np.array([m.body(rm.body_name(k, n)).id for k in range(n)])
        self.rope_geom_ids = np.array([g for g in range(m.ngeom) if m.geom_bodyid[g] in set(self.rope_body_ids)])
        self.table_geom_id = m.geom("table").id
        self._last_site = m.site(f"{rm.ROPE_PREFIX}S_last").id
        # Local x-offset of vertex k+1 in body k frame (segment lengths).
        self._seg_len = np.array([np.linalg.norm(self.initial_vertices[k + 1] - self.initial_vertices[k])
                                  for k in range(n)])
        self._gripper_body = [m.body(rm.gripper_name(a)).id for a in range(rm.N_ARMS)]
        self._mocap = [int(m.body_mocapid[b]) for b in self._gripper_body]
        self._weld_ids = np.array([[m.equality(rm.weld_name(a, k)).id for k in range(n)]
                                   for a in range(rm.N_ARMS)])
        self._held: list[int | None] = [None] * rm.N_ARMS  # equality id of the active weld
        self._held_seg: list[int | None] = [None] * rm.N_ARMS
        self._held_t: list[float] = [0.0] * rm.N_ARMS
        self._renderer: mujoco.Renderer | None = None
        self._camera_model = rm.camera_model(config)
        mujoco.mj_forward(m, self.data)

    # ------------------------------------------------------------ physics --
    @property
    def time(self) -> float:
        return float(self.data.time)

    @property
    def timestep(self) -> float:
        return float(self.model.opt.timestep)

    def step(self, n: int = 1) -> None:
        for _ in range(int(n)):
            mujoco.mj_step(self.model, self.data)

    def settle(self, seconds: float) -> None:
        self.step(int(round(seconds / self.timestep)))

    # ------------------------------------------------------- ground truth --
    def rope_centerline(self) -> np.ndarray:
        """(n_segments+1, 3) centerline vertices, end A -> end B (both ends included)."""
        V = np.empty((self.n_segments + 1, 3))
        V[:-1] = self.data.xpos[self.rope_body_ids]
        V[-1] = self.data.site_xpos[self._last_site]
        return V

    def rope_length(self) -> float:
        return float(np.sum(np.linalg.norm(np.diff(self.rope_centerline(), axis=0), axis=1)))

    def min_nonadjacent_distance(self, min_index_gap: int = 3) -> float:
        """Smallest axis-to-axis distance between rope segments i, j with j - i >= min_index_gap.

        Contacts are excluded between segments i, i+1 (joint) and i, i+2 (see
        rope_model), so gap 3 is the first pair that physically collides. Two
        crossing strands resting on each other give ~ one diameter.
        """
        V = self.rope_centerline()
        n = self.n_segments
        I, J = np.triu_indices(n, k=min_index_gap)
        if len(I) == 0:
            return float("inf")
        return float(segment_distances(V[I], V[I + 1], V[J], V[J + 1]).min())

    def max_penetration(self) -> float:
        """Deepest current contact penetration (m, >= 0) among rope contacts."""
        d = self.data
        if d.ncon == 0:
            return 0.0
        dist = d.contact.dist[: d.ncon]
        return float(max(0.0, -dist.min()))

    def is_stable(self) -> bool:
        d = self.data
        if not (np.all(np.isfinite(d.qpos)) and np.all(np.isfinite(d.qvel))):
            return False
        # MuJoCo silently resets mjData after a divergence (bad qacc): treat as unstable.
        if d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number > 0:
            return False
        V = self.rope_centerline()
        if not np.all(np.isfinite(V)):
            return False
        if np.any(np.abs(V[:, :2]) > 2.0) or V[:, 2].min() < -0.3 * self.cfg.rope.diameter or V[:, 2].max() > 1.0:
            return False
        lin = d.cvel[self.rope_body_ids, 3:]
        if np.linalg.norm(lin, axis=1).max() > self.MAX_LIN_SPEED:
            return False
        if self.max_penetration() > self.MAX_PENETRATION_FRAC * self.cfg.rope.diameter:
            return False
        return True

    # ------------------------------------------------------------ grippers --
    def gripper_mocap_position(self, arm: int) -> np.ndarray:
        return self.data.mocap_pos[self._mocap[arm]].copy()

    def set_gripper_mocap(self, arm: int, pos: np.ndarray, quat: np.ndarray | None = None) -> None:
        self.data.mocap_pos[self._mocap[arm]] = np.asarray(pos, dtype=float)
        if quat is not None:
            self.data.mocap_quat[self._mocap[arm]] = np.asarray(quat, dtype=float)

    def is_attached(self, arm: int) -> bool:
        return self._held[arm] is not None

    def held_segment(self, arm: int) -> int | None:
        return self._held_seg[arm]

    def held_point(self, arm: int) -> np.ndarray | None:
        """World position of the rope point currently welded to `arm` (None if not holding)."""
        k = self._held_seg[arm]
        if k is None:
            return None
        b = self.rope_body_ids[k]
        off = np.array([self._held_t[arm] * self._seg_len[k], 0.0, 0.0])
        return self.data.xpos[b] + self.data.xmat[b].reshape(3, 3) @ off

    def point_on_segment(self, k: int, t: float) -> np.ndarray:
        b = self.rope_body_ids[k]
        off = np.array([t * self._seg_len[k], 0.0, 0.0])
        return self.data.xpos[b] + self.data.xmat[b].reshape(3, 3) @ off

    def attach(self, arm: int, segment: int, t: float = 0.0) -> None:
        """Weld gripper `arm` to rope segment `segment` at fraction t along it (0 = vertex k).

        The mocap is teleported to the grip point with the segment's orientation
        and the weld's relative pose is set to identity with the anchor at the
        grip point, so activation causes no jump.
        """
        if self._held[arm] is not None:
            self.detach(arm)
        k = int(segment)
        t = float(np.clip(t, 0.0, 1.0))
        b = self.rope_body_ids[k]
        p = self.point_on_segment(k, t)
        self.set_gripper_mocap(arm, p, self.data.xquat[b].copy())
        eq = int(self._weld_ids[arm, k])
        m = self.model
        # eq_data layout for welds: anchor (3, in body2 frame), relpos (3), relquat (4), torquescale.
        m.eq_data[eq, 0:3] = [t * self._seg_len[k], 0.0, 0.0]
        m.eq_data[eq, 3:6] = 0.0
        m.eq_data[eq, 6:10] = [1.0, 0.0, 0.0, 0.0]
        self.data.eq_active[eq] = 1
        self._held[arm] = eq
        self._held_seg[arm] = k
        self._held_t[arm] = t
        mujoco.mj_forward(m, self.data)

    def detach(self, arm: int) -> None:
        eq = self._held[arm]
        if eq is not None:
            self.data.eq_active[eq] = 0
        self._held[arm] = None
        self._held_seg[arm] = None

    def park(self, arm: int) -> None:
        self.set_gripper_mocap(arm, rm.park_position(self.cfg, arm), [1.0, 0, 0, 0])

    def weld_force(self, arm: int) -> np.ndarray:
        """Force (3,) the rope exerts on gripper `arm`, world frame, N. Zero if not holding.

        Read from the translational rows of the active weld in efc_force. For a
        weld with body1 = gripper (mocap, no dofs) and body2 = rope, the
        constraint residual is pos1 - pos2 and the generalized force on the rope
        is J2^T(-f), i.e. the rope receives -f and, by reaction, the gripper
        receives +f. Checked by the hanging-rope test (force points down).
        """
        eq = self._held[arm]
        if eq is None:
            return np.zeros(3)
        d = self.data
        rows = np.nonzero((d.efc_type[: d.nefc] == mujoco.mjtConstraint.mjCNSTR_EQUALITY)
                          & (d.efc_id[: d.nefc] == eq))[0]
        if len(rows) < 3:
            return np.zeros(3)
        return np.array(d.efc_force[rows[:3]], dtype=float)

    # ----------------------------------------------------------- rendering --
    def camera_model(self) -> CameraModel:
        return self._camera_model

    def _get_renderer(self) -> mujoco.Renderer:
        if self._renderer is None:
            c = self.cfg.camera
            self._renderer = mujoco.Renderer(self.model, c.height_px, c.width_px)
            self._scene_opt = mujoco.MjvOption()
            self._scene_opt.geomgroup[rm.GRIPPER_GROUP] = 0
        return self._renderer

    def render_rgbd(self) -> tuple[np.ndarray, np.ndarray]:
        """Noise-free (rgb uint8 HxWx3, depth float32 HxW in meters along the optical axis).

        mujoco.Renderer's depth mode already linearises the OpenGL depth buffer
        to camera-z distance using znear/zfar (vis.map * stat.extent); this is
        the same quantity as `CameraModel` depth (camera z), verified in tests.
        """
        r = self._get_renderer()
        r.update_scene(self.data, camera=rm.CAMERA_NAME, scene_option=self._scene_opt)
        rgb = r.render().copy()
        r.enable_depth_rendering()
        r.update_scene(self.data, camera=rm.CAMERA_NAME, scene_option=self._scene_opt)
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
