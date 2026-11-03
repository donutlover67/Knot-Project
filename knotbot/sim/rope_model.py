"""MJCF builder for the rope-on-table scene.

The rope is a MuJoCo ``<composite type="cable">`` driven by the
``mujoco.elasticity.cable`` plugin (``flat=true``: the rest shape is straight,
so the rope has no memory of the shape it was created in). The cable is a
chain of ``n_segments`` rigid capsules joined by ball joints, so it is
inextensible by construction; only bending/twist are elastic.

Body ``k`` of the chain spans centerline vertex ``k`` (its frame origin) to
vertex ``k+1`` (at local ``(seg_len_k, 0, 0)``; the body x axis runs along the
segment). The last vertex is the site ``RS_last``.

Friction. MuJoCo combines two geoms' friction with an element-wise max unless
one geom has a higher ``priority``, in which case that geom's friction is used.
The table geom has ``priority=1`` and ``friction=rope.friction_table``, so all
rope-table contacts use exactly ``friction_table``. Rope geoms have
``friction=rope.friction_rope`` and equal priority among themselves, so all
rope-rope contacts use exactly ``friction_rope`` (max of equal values).

Grippers are two mocap bodies with visual-only geoms in geom group 5 (hidden
from the camera render). Each gripper has one pre-declared, inactive weld
equality per rope body; ``RopeSim`` activates one at grasp time.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from knotbot.config import Config
from knotbot.core.types import CameraModel

ROPE_PREFIX = "R"
CAMERA_NAME = "overhead"
GRIPPER_GROUP = 5  # geom group of the (hidden) gripper markers
N_ARMS = 2
PARK_HEIGHT = 0.25  # m, idle gripper height

# Soft-constraint parameters (see docs in RopeSim / report).
CONTACT_SOLREF = (0.004, 1.0)  # stiffer than default (0.02, 1): limits rope-rope penetration
CONTACT_SOLIMP = (0.95, 0.99, 0.001, 0.5, 2.0)
# Rope geoms start generating contact force 0.5 mm before touching. This keeps
# crossing strands >= ~0.94 diameters apart (axis to axis) even when dragged
# hard, at the cost of the rope resting 0.5 mm above the table.
ROPE_MARGIN = 0.0005
WELD_SOLREF = (0.004, 1.0)
WELD_SOLIMP = (0.95, 0.99, 0.001, 0.5, 2.0)


def body_name(k: int, n_segments: int) -> str:
    if k == 0:
        return f"{ROPE_PREFIX}B_first"
    if k == n_segments - 1:
        return f"{ROPE_PREFIX}B_last"
    return f"{ROPE_PREFIX}B_{k}"


def weld_name(arm: int, k: int) -> str:
    return f"grip{arm}_seg{k}"


def gripper_name(arm: int) -> str:
    return f"gripper{arm}"


def park_position(cfg: Config, arm: int) -> np.ndarray:
    bx, by = cfg.workspace.arm_bases[arm]
    return np.array([bx, by, PARK_HEIGHT])


def _arc(points: np.ndarray) -> np.ndarray:
    return np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])


def prepare_centerline(cfg: Config, centerline: np.ndarray, tol: float = 0.05) -> np.ndarray:
    """Resample an ordered (M,3) polyline to n_segments+1 vertices of length rope.length.

    Steps: clamp z >= rope radius (nothing starts inside the table), resample at
    equal arc length, then rebuild the polyline by walking the resampled segment
    directions with segment length exactly ``length / n_segments`` and translate
    it back onto the input centroid. Raises ValueError if the input length is off
    by more than ``tol`` (relative).
    """
    rc = cfg.rope
    P = np.asarray(centerline, dtype=float)
    if P.ndim != 2 or P.shape[1] != 3 or len(P) < 2:
        raise ValueError("centerline must be an (M,3) array with M >= 2")
    if not np.all(np.isfinite(P)):
        raise ValueError("centerline contains non-finite values")
    P = P.copy()
    P[:, 2] = np.maximum(P[:, 2], rc.radius)
    s = _arc(P)
    L_in = s[-1]
    if L_in <= 0 or abs(L_in - rc.length) > tol * rc.length:
        raise ValueError(f"centerline length {L_in:.4f} m differs from rope.length "
                         f"{rc.length:.4f} m by more than {tol:.0%}")
    n = rc.n_segments
    u = np.linspace(0.0, L_in, n + 1)
    Q = np.stack([np.interp(u, s, P[:, k]) for k in range(3)], axis=1)
    d = np.diff(Q, axis=0)
    norms = np.linalg.norm(d, axis=1)
    if np.any(norms < 1e-9):
        raise ValueError("degenerate centerline (zero-length segment after resampling)")
    d /= norms[:, None]
    V = np.vstack([np.zeros(3), np.cumsum(d * rc.segment_length, axis=0)])
    V += Q.mean(axis=0) - V.mean(axis=0)
    # Translation may push a vertex slightly below the radius; lift the whole rope if so.
    V[:, 2] += max(0.0, rc.radius - V[:, 2].min())
    return V


def camera_model(cfg: Config) -> CameraModel:
    c = cfg.camera
    return CameraModel.overhead(c.height, c.width_px, c.height_px, c.fovy_deg)


def _fmt(v) -> str:
    return " ".join(f"{float(x):.6g}" for x in v)


def build_mjcf(cfg: Config, vertices: np.ndarray) -> str:
    """MJCF string for the scene. `vertices` must come from prepare_centerline."""
    rc, tc, cc, sc = cfg.rope, cfg.table, cfg.camera, cfg.sim
    n = rc.n_segments
    assert vertices.shape == (n + 1, 3)
    verts = " ".join(f"{a:.6f} {b:.6f} {c:.6f}" for a, b, c in vertices)
    seg_mass = rc.mass_per_meter * rc.segment_length
    hx, hy = tc.half_size

    grippers = []
    for arm in range(N_ARMS):
        col = "0.1 0.9 0.1 0.6" if arm == 0 else "0.9 0.9 0.1 0.6"
        grippers.append(
            f'<body name="{gripper_name(arm)}" mocap="true" pos="{_fmt(park_position(cfg, arm))}">'
            f'<geom type="sphere" size="0.008" contype="0" conaffinity="0" group="{GRIPPER_GROUP}" '
            f'rgba="{col}" mass="0.001"/></body>')

    excludes = [f'<exclude body1="{body_name(k, n)}" body2="{body_name(k + 2, n)}"/>'
                for k in range(n - 2)]
    welds = [f'<weld name="{weld_name(arm, k)}" body1="{gripper_name(arm)}" body2="{body_name(k, n)}" '
             f'active="false" solref="{_fmt(WELD_SOLREF)}" solimp="{_fmt(WELD_SOLIMP)}"/>'
             for arm in range(N_ARMS) for k in range(n)]

    return f"""<mujoco model="knotbot_rope">
  <compiler angle="radian"/>
  <extension><plugin plugin="mujoco.elasticity.cable"/></extension>
  <option timestep="{sc.timestep}" solver="{sc.solver}" cone="elliptic" impratio="1"
          integrator="implicitfast" iterations="50" tolerance="1e-6" ls_iterations="20"/>
  <statistic extent="1" center="0 0 0"/>
  <visual>
    <global offwidth="{max(cc.width_px, 640)}" offheight="{max(cc.height_px, 480)}"/>
    <map znear="0.05" zfar="5"/>
    <headlight ambient="0.28 0.28 0.28" diffuse="0.10 0.10 0.10" specular="0 0 0"/>
  </visual>
  <default>
    <geom solref="{_fmt(CONTACT_SOLREF)}" solimp="{_fmt(CONTACT_SOLIMP)}"/>
  </default>
  <worldbody>
    <light name="key" pos="0.3 -0.3 2.0" dir="-0.15 0.15 -1" directional="true"
           diffuse="0.40 0.40 0.40" specular="0.03 0.03 0.03" castshadow="false"/>
    <light name="fill" pos="-0.4 0.4 2.0" dir="0.2 -0.2 -1" directional="true"
           diffuse="0.12 0.12 0.12" specular="0 0 0" castshadow="false"/>
    <geom name="table" type="plane" size="{hx} {hy} 0.01" priority="1"
          friction="{rc.friction_table} 0.005 0.0001" rgba="{_fmt(tc.color_rgba)}"/>
    <camera name="{CAMERA_NAME}" pos="0 0 {cc.height}" xyaxes="1 0 0 0 1 0" fovy="{cc.fovy_deg}"/>
    <composite prefix="{ROPE_PREFIX}" type="cable" vertex="{verts}" initial="free">
      <plugin plugin="mujoco.elasticity.cable">
        <config key="twist" value="{rc.twist_stiffness}"/>
        <config key="bend" value="{rc.bend_stiffness}"/>
        <config key="vmax" value="0"/>
        <config key="flat" value="true"/>
      </plugin>
      <joint kind="main" damping="{rc.joint_damping}"/>
      <geom type="capsule" size="{rc.radius}" condim="3" margin="{ROPE_MARGIN}" mass="{seg_mass}"
            friction="{rc.friction_rope} 0.005 0.0001" rgba="{_fmt(rc.color_rgba)}"/>
    </composite>
    {"".join(grippers)}
  </worldbody>
  <contact>{"".join(excludes)}</contact>
  <equality>{"".join(welds)}</equality>
</mujoco>"""


@dataclass
class RopeModel:
    model: mujoco.MjModel
    vertices0: np.ndarray  # (n+1, 3) initial vertices actually used
    xml: str


def build_model(cfg: Config, centerline: np.ndarray) -> RopeModel:
    V = prepare_centerline(cfg, centerline)
    xml = build_mjcf(cfg, V)
    model = mujoco.MjModel.from_xml_string(xml)
    return RopeModel(model=model, vertices0=V, xml=xml)
