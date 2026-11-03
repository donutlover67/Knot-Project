"""Camera perception: overhead RGB-D frame -> ordered rope centerline + planar diagram.

Pipeline (see :class:`CameraPerception`):

1. Rope mask = "blue" chromaticity test ((b - max(r, g)) / max(rgb): invariant to
   light intensity) AND height above a robustly fitted table plane (5-80 mm),
   cleaned with morphology; small blobs dropped. Missing depth trusts color.
2. Strands lying side by side are split along the height valley between them
   (not near stacked crossings). Skeleton (skimage) -> pixel graph: endpoint and
   junction clusters joined by pixel chains. Short spurs are pruned.
3. Junction regions: junctions joined by a very short edge are one junction. The
   remaining T junctions (3 branches) are halves of shallow X crossings, or of a
   collapsed bigon (two strands stacked along a band), so pairs of T's joined by an
   edge are merged ("link" regions) - several merge hypotheses are tried.
4. At each region the branches are paired. Compact regions: maximum straightness
   (local directions over ~14 px) plus a height test: a rope top ~2 diameters high
   in the core means the strands cross (opposite branches pair), else they only
   touch (neighbouring branches pair). Link regions: each strand runs through the
   band; leaving on its entry side means a bigon (2 crossings), else 1 crossing.
5. Trace from one rope end to the other through the pairings. Pairing combinations
   are searched best-first and scored (every region traversed the right number of
   times, all skeleton used, path crossings == crossings the image shows, path length
   vs the known rope length, straightness). Two pieces separated by a small gap are
   joined if their ends face each other.
6. Heights: rope-top height from depth, centerline z = top - r. At each crossing the
   pass whose top is higher just outside the other strand's footprint (nearest the
   crossing) is OVER; the under pass gets z = r there, the over pass >= 2.2 r. In a
   bigon an ambiguous end follows the other end (strands swap on top when the band
   height dips mid-way, as in a twisted bigon of an overhand). xy comes from
   intersecting each pixel's ray with the plane at the centerline height (the
   silhouette center of a cylinder lies on the ray through its axis), which removes
   the perspective bias of using the top surface.
7. Light smoothing (3 mm), resample to ~1 cm, planar diagram.

Mid-episode additions (rope states after a pull):
- Hairpins: a dead-end skeleton branch ~2 rope widths wide is a rope folded back
  with touching legs; while there are more than 2 dead ends, such branches are
  replaced by a loop (two parallel legs), so the trace goes out and back.
- Doubled bands: two T junctions joined by a long branch that is stacked (~2 d high)
  or ~2 widths wide are merged as one band region (up to `band_max_factor` widths);
  every strand through a band follows it (the band length counts for the path).
- Gap bridges: rope pieces are joined by a global matching of dead ends (tips that
  run into more rope must be paired; tips on the table are rope ends).
- Mode "occlusion" (fallback when the junction mode is invalid): low pixels next to
  a strand lying on top are cut away, and each under strand is re-joined beneath
  the over strand by a bridge (which is then an under pass by construction).
- Extra validity checks against confident-but-wrong answers: the pairing must be one
  of the two straightest consistent ones, every crossing needs >= 1 mm of height
  evidence, a long band with an odd crossing count is rejected (1 or 3 is
  ambiguous), occlusion bridges must cross something, and a broken frame (mostly
  missing depth) is reported as such.

valid=False (with the reason in `notes`) when: no rope, not exactly two rope ends,
a crossing region not traversed the expected number of times, skeleton left off the
path, the path's crossings disagree with the crossings seen in the image, or the
path length is off the rope length by more than `length_tolerance`.

No MuJoCo; only numpy / scipy / scikit-image.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from scipy import ndimage as ndi
from scipy.ndimage import gaussian_filter1d
from skimage.morphology import disk, skeletonize

from knotbot.config import Config
from knotbot.core.types import CameraModel, Observation, SensorFrame
from knotbot.perception.base import Perception
from knotbot.topology.diagram import arc_length, planar_diagram

_N8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


# ------------------------------------------------------------------ params ----
@dataclass
class CameraPerceptionParams:
    blue_ratio: float = 0.30  # (b - max(r, g)) / max(r, g, b) for rope pixels
    blue_min_diff: float = 18.0  # b - max(r, g) in 0..255 units
    min_height: float = 0.003  # m above table plane for a rope pixel
    max_height: float = 0.08  # m; above this it is not rope on the table (e.g. an arm)
    min_component_px: int = 120
    spur_factor: float = 1.3  # spurs shorter than spur_factor * rope width (px) are pruned
    merge_factor: float = 1.8  # junctions joined by an edge shorter than this * width merge
    merge_t_factor: float = 8.0
    band_max_factor: float = 30.0
    hairpin_width: float = 1.45  # dead-end branch this many rope widths wide = folded rope  # T's joined by a doubled band (two strands) merge up to this  # ... two T junctions (3 branches each) merge up to this
    dir_skip_factor: float = 0.9  # skip this * width px next to a junction for direction
    dir_len_px: float = 14.0  # length over which branch direction is estimated
    trim_factor: float = 0.9  # trim branches this * width px away from junction pixels
    ou_inner_factor: float = 0.65  # over/under samples: outside other strand by this * width
    ou_outer_factor: float = 3.0  # ... and within this * width (arc) of the crossing center
    ou_decay_factor: float = 0.7  # weight decay (* width) away from the other strand
    under_radius: float = 0.016  # m, under pass set to z = r within this distance of center
    smooth_sigma: float = 0.003  # m, smoothing of the traced path before resampling
    spacing: float = 0.01  # m, output point spacing
    length_tolerance: float = 0.25  # relative path length error for valid
    short_path_tolerance: float = 0.025  # path shorter than rope by more -> invalid (tuned in sim)
    max_bridge_factor: float = 4.0
    ou_min_evidence: float = 0.001  # m; a crossing with less height difference -> invalid
    ou_confident: float = 0.0025  # m; over/under height difference considered decisive
    bigon_dip: float = 0.3  # band height dip (* diameter) that marks a twisted bigon
    valley_depth: float = 0.0025
    max_missing_depth: float = 0.3  # more missing depth than this = broken frame
    fill_holes_px: int = 12
    seethrough_height: float = -1.0  # m; mask pixels this low show the table (a hole); <0 = off (no net gain measured)
    mask_smooth_px: float = 1.0
    modes: tuple = ("junction", "occlusion")  # tried in order; first valid one is used
    always_compare: bool = False  # run all modes and require agreement
    cut_low: float = 1.3  # occlusion cut: low pixel below this * diameter ...
    cut_high: float = 1.55  # ... next to a pixel above this * diameter ...
    cut_step: float = 0.005  # ... at least this much (m) higher
    max_occl_bridge_factor: float = 9.0
    bridge_penalty: float = 1.0
    max_pairing_rank: int = 1  # traces needing a less likely pairing are reported invalid  # search cost added per gap bridge  # longest bridge under an occluding strand (* width)  # m, contact line between touching strands  # join broken pieces whose ends are within this * width


# ------------------------------------------------------------- graph types ----
@dataclass
class _Edge:
    a: int  # node id at chain[0]
    b: int  # node id at chain[-1]
    chain: np.ndarray  # (K, 2) int (row, col), node pixels included at both ends

    @property
    def length(self) -> float:
        if len(self.chain) < 2:
            return 0.0
        return float(np.linalg.norm(np.diff(self.chain, axis=0), axis=1).sum())


@dataclass
class _Region:
    nodes: list
    pixels: np.ndarray  # (K, 2) core pixels (junction clusters + internal edges)
    center: np.ndarray  # (2,) row, col
    ends: list = field(default_factory=list)  # [(edge_id, side)] side 0 -> chain[0] at region
    dirs: list = field(default_factory=list)  # outward unit directions (row, col)
    pairing: dict = field(default_factory=dict)  # end index -> end index
    options: list = field(default_factory=list)  # [(straightness, pairing)] best first
    end_pos: list = field(default_factory=list)  # first trimmed pixel of each branch
    core_top: float = float("nan")  # 90th pct rope-top height in the core (m)
    looks_crossing: bool = True
    visits: int = 0
    # Two T junctions merged through a band where both strands overlap:
    # (n1 pixel, n2 pixel, band pixels n1 -> n2). None for a compact junction.
    link: Optional[tuple] = None
    end_node: list = field(default_factory=list)  # 0 / 1: end attaches at n1 / n2
    end_side: list = field(default_factory=list)  # +1 / -1: side of the band axis

    def mode(self, pairing: Optional[dict] = None) -> str:
        """How the strands go through this region under a branch pairing:
        'x' one crossing, 'bigon' two crossings (strands overlap along the band and
        come out on the side they entered), 'touch' no crossing, 'pass' (<4 ends)."""
        pr = self.pairing if pairing is None else pairing
        if len(self.ends) < 4:
            return "pass"
        if len(self.ends) > 4 or self.link is None or len(pr) < 4:
            return "x" if self.looks_crossing else "touch"
        a = 0
        b = pr[0]
        if self.end_node[a] == self.end_node[b]:
            return "x" if self.looks_crossing else "touch"  # U-turn pairing (unlikely)
        if self.end_side[a] == self.end_side[b]:
            return "bigon" if self.looks_crossing else "touch"
        return "x"

    @property
    def n_cross(self) -> int:
        return {"x": 1, "bigon": 2}.get(self.mode(), 0)

    @property
    def is_crossing(self) -> bool:
        return self.n_cross > 0


# ------------------------------------------------------------- utilities ----
def _neighbors(skel: np.ndarray, r: int, c: int):
    H, W = skel.shape
    for dr, dc in _N8:
        rr, cc = r + dr, c + dc
        if 0 <= rr < H and 0 <= cc < W and skel[rr, cc]:
            yield rr, cc


def _build_graph(skel: np.ndarray):
    """Pixel skeleton -> (node labels, node pixel lists, edges)."""
    k = np.ones((3, 3), int)
    k[1, 1] = 0
    deg = ndi.convolve(skel.astype(int), k, mode="constant") * skel
    node_mask = skel & (deg != 2)
    labels, n_nodes = ndi.label(node_mask, structure=np.ones((3, 3)))
    node_pix = [np.argwhere(labels == i + 1) for i in range(n_nodes)]
    visited = np.zeros_like(skel, bool)
    edges: list[_Edge] = []
    for nid in range(n_nodes):
        for p in node_pix[nid]:
            p = tuple(p)
            for q in _neighbors(skel, *p):
                if node_mask[q] or visited[q]:
                    continue
                chain = [p, q]
                visited[q] = True
                prev, cur = p, q
                end_node = None
                while True:
                    cands = [x for x in _neighbors(skel, *cur) if x != prev and not (x in chain[-3:])]
                    nodes = [x for x in cands if node_mask[x]]
                    if nodes:
                        # Prefer a node pixel of a different cluster if two are adjacent.
                        nodes.sort(key=lambda x: labels[x] == nid + 1 and len(chain) <= 2)
                        chain.append(nodes[0])
                        end_node = labels[nodes[0]] - 1
                        break
                    cands = [x for x in cands if not visited[x]]
                    if not cands:
                        break
                    prev, cur = cur, cands[0]
                    visited[cur] = True
                    chain.append(cur)
                if end_node is None:
                    continue  # dangling (should not happen) -> ignore
                edges.append(_Edge(nid, int(end_node), np.array(chain, int)))
    # Pure cycles (skeleton loops with no node at all).
    cycles_px = int((skel & ~node_mask & ~visited).sum())
    return labels, node_pix, edges, cycles_px


def _incident_count(n_nodes: int, edges: list[_Edge]) -> np.ndarray:
    cnt = np.zeros(n_nodes, int)
    for e in edges:
        cnt[e.a] += 1
        cnt[e.b] += 1
    return cnt


def _prune_spurs(skel: np.ndarray, spur_len: float, max_iter: int = 6):
    skel = skel.copy()
    for _ in range(max_iter):
        labels, node_pix, edges, cyc = _build_graph(skel)
        cnt = _incident_count(len(node_pix), edges)
        removed = False
        for e in edges:
            for term, other, chain in ((e.a, e.b, e.chain), (e.b, e.a, e.chain[::-1])):
                if cnt[term] == 1 and cnt[other] >= 3 and e.length < spur_len:
                    # remove chain pixels except the junction-side node pixel
                    for r, c in chain[:-1]:
                        skel[r, c] = False
                    for r, c in node_pix[term]:
                        skel[r, c] = False
                    cnt[term] = 0
                    cnt[other] -= 1
                    removed = True
                    break
        if not removed:
            return skel, (labels, node_pix, edges, cyc)
        skel = skeletonize(skel)
    return skel, _build_graph(skel)


def _remove_small(mask: np.ndarray, min_px: int) -> np.ndarray:
    lab, n = ndi.label(mask, structure=np.ones((3, 3)))
    if n == 0:
        return mask
    sizes = np.bincount(lab.ravel())
    keep = sizes >= min_px
    keep[0] = False
    return keep[lab]


def _fill_small_holes(mask: np.ndarray, max_px: int) -> np.ndarray:
    lab, n = ndi.label(~mask)
    if n == 0:
        return mask
    sizes = np.bincount(lab.ravel())
    small = sizes <= max_px
    small[0] = False
    return mask | small[lab]


def _hermite(p0, t0, p1, t1, n):
    s = np.linspace(0, 1, n)[:, None]
    return ((2 * s**3 - 3 * s**2 + 1) * p0 + (s**3 - 2 * s**2 + s) * t0
            + (-2 * s**3 + 3 * s**2) * p1 + (s**3 - s**2) * t1)


def _cumlen(p: np.ndarray) -> np.ndarray:
    if len(p) < 2:
        return np.zeros(len(p))
    return np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])


# ------------------------------------------------------------- perception ----
class CameraPerception(Perception):
    """Rope perception from one overhead RGB-D frame (no ground truth used)."""

    name = "camera"

    def __init__(self, config: Optional[Config] = None, params: Optional[CameraPerceptionParams] = None):
        self.config = config or Config()
        self.p = params or CameraPerceptionParams()
        self.last_debug: dict = {}

    # ---------------------------------------------------------- public ----
    def perceive(self, frame: SensorFrame) -> Observation:
        results = []
        for mode in self.p.modes:
            self.last_debug = {"mode": mode}
            try:
                obs = self._perceive(frame, mode)
            except _TraceFailure as exc:
                obs = self._invalid(f"[{mode}] {exc}")
            results.append((mode, obs, self.last_debug))
            if obs.valid and mode == self.p.modes[0] and not self.p.always_compare:
                break
        return self._choose(results)

    def rope_mask(self, frame: SensorFrame):
        """Public access to the rope segmentation: (mask, height above table, depth-valid, plane coefs)."""
        return self._mask(frame)

    def rough_rope_points(self, frame: SensorFrame, max_points: int = 4000) -> Optional[np.ndarray]:
        """Rope mask pixels as world points (x, y, height of rope top above the table).

        No tracing: this works even when the rope cannot be traced (stacked or
        touching strands) and is meant for recovery moves.
        """
        try:
            mask, height, ok, _plane = self._mask(frame)
        except Exception:
            return None
        sel = mask & ok & np.isfinite(height)
        if sel.sum() < 20:
            return None
        vv, uu = np.nonzero(sel)
        if len(vv) > max_points:
            k = np.linspace(0, len(vv) - 1, max_points).astype(int)
            vv, uu = vv[k], uu[k]
        uv = np.stack([uu, vv], 1).astype(float)
        P = frame.camera.unproject(uv, frame.depth[vv, uu].astype(float))
        return np.c_[P[:, :2], height[vv, uu]]

    def _choose(self, results) -> Observation:
        """Pick among the per-mode observations. A valid one wins; if two modes are
        valid but disagree on the crossings, report invalid (better than a confident
        wrong diagram)."""
        valid = [(m, o, d) for m, o, d in results if o.valid]
        if not valid:
            m, o, d = results[0]
            self.last_debug = d
            o.notes = " | ".join(f"[{m2}] {o2.notes}" if not o2.notes.startswith("[") else o2.notes
                                 for m2, o2, _ in results)
            return o
        m, o, d = valid[0]
        self.last_debug = d
        if len(valid) > 1:
            codes = {self._signature(o2) for _, o2, _ in valid}
            if len(codes) > 1:
                o.valid = False
                o.notes = "modes disagree: " + " | ".join(f"[{m2}] {o2.notes}" for m2, o2, _ in valid)
                return o
        o.notes = f"[{m}] {o.notes}"
        return o

    @staticmethod
    def _signature(obs: Observation) -> tuple:
        """Orientation-free summary of a diagram: crossing count + over/under sequence."""
        seq = [ov for _, _, ov in obs.diagram.passes()]
        return (len(obs.diagram.crossings), min(tuple(seq), tuple(seq[::-1])))

    # --------------------------------------------------------- helpers ----
    def _invalid(self, reason: str, centerline: Optional[np.ndarray] = None) -> Observation:
        c = centerline if centerline is not None and len(centerline) >= 2 else np.zeros((2, 3))
        return Observation(diagram=planar_diagram(c), source="camera", valid=False, notes=reason)

    def _table_and_heights(self, frame: SensorFrame, color: np.ndarray):
        cam = frame.camera
        H, W = frame.depth.shape
        depth = frame.depth.astype(np.float64)
        ok = np.isfinite(depth) & (depth > 0)
        vv, uu = np.mgrid[0:H, 0:W]
        uv = np.stack([uu.ravel(), vv.ravel()], 1)
        pts = cam.unproject(uv, np.where(ok, depth, 1.0).ravel()).reshape(H, W, 3)
        # Robust plane z = a x + b y + c on non-rope pixels (subsampled).
        sel = ok & ~ndi.binary_dilation(color, iterations=4)
        idx = np.argwhere(sel[::4, ::4]) * 4
        P = pts[idx[:, 0], idx[:, 1]]
        coef = np.array([0.0, 0.0, float(np.median(P[:, 2])) if len(P) else 0.0])
        inl = np.ones(len(P), bool)
        for thr in (0.01, 0.004, 0.003):
            if inl.sum() < 50:
                break
            A = np.c_[P[inl, 0], P[inl, 1], np.ones(inl.sum())]
            coef, *_ = np.linalg.lstsq(A, P[inl, 2], rcond=None)
            res = P[:, 2] - (coef[0] * P[:, 0] + coef[1] * P[:, 1] + coef[2])
            inl = np.abs(res) < thr
        plane = coef[0] * pts[..., 0] + coef[1] * pts[..., 1] + coef[2]
        height = np.where(ok, pts[..., 2] - plane, np.nan)
        return height, ok, coef

    def _mask(self, frame: SensorFrame):
        p = self.p
        rgb = frame.rgb.astype(np.float64)
        rgb = ndi.uniform_filter(rgb, size=(3, 3, 1))  # mild denoise
        mx_rg = np.maximum(rgb[..., 0], rgb[..., 1])
        diff = rgb[..., 2] - mx_rg
        ratio = diff / (rgb.max(axis=2) + 1.0)
        color = (ratio > p.blue_ratio) & (diff > p.blue_min_diff)
        height, ok, plane = self._table_and_heights(frame, color)
        h = np.nan_to_num(height, nan=0.0)
        hmed = ndi.median_filter(h, size=3)
        # Missing depth: trust color there.
        height_ok = (~ok) | ((hmed > p.min_height) & (hmed < p.max_height))
        mask = color & height_ok
        mask = ndi.binary_opening(mask, structure=disk(1))
        mask = ndi.binary_closing(mask, structure=disk(1))
        mask = _fill_small_holes(mask, p.fill_holes_px)
        # Table seen through a small hole (a tight loop): keep it open even when
        # the color image smears it shut.
        # (raw depth: a 2-3 px hole disappears under any smoothing; rope pixels are
        # >= 5 mm high so 1 mm sensor noise rarely reaches the threshold)
        low = ok & (h < p.seethrough_height)
        self._seethrough = low & (ndi.uniform_filter(low.astype(float), 3) > 0.3)
        mask &= ~self._seethrough
        mask = _remove_small(mask, p.min_component_px)
        return mask, height, ok, plane

    def _valleys(self, height: np.ndarray, mask: np.ndarray, w: float) -> np.ndarray:
        """Mask pixels lower than the rope on BOTH sides (the contact line between two
        touching strands). Rope edges (table on one side) and the under strand next to
        an over strand (table on the far side) are not valleys."""
        p = self.p
        h = np.where(np.isfinite(height), height, 0.0)
        h = np.where(mask, h, 0.0)
        hs = ndi.gaussian_filter(h, 1.0)
        k = max(int(round(0.45 * w)), 2)
        out = np.zeros_like(mask)
        H, W = h.shape
        pad = np.pad(hs, k, mode="edge")
        for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
            a = pad[k + dr * k: k + dr * k + H, k + dc * k: k + dc * k + W]
            b = pad[k - dr * k: k - dr * k + H, k - dc * k: k - dc * k + W]
            out |= hs < np.minimum(a, b) - p.valley_depth
        out &= mask
        # Not near crossings (rope stacked 2 high): there the wedge between the
        # strands looks like a valley but the skeleton junction must stay connected.
        stacked = hs > 1.5 * self.config.rope.diameter
        out &= ~ndi.binary_dilation(stacked, structure=disk(max(int(round(w)), 1)))
        return ndi.binary_dilation(out, structure=np.ones((2, 2), bool)) & mask

    def _perceive(self, frame: SensorFrame, mode: str = "junction") -> Observation:
        p = self.p
        self._mode = mode
        r = self.config.rope.radius
        cam: CameraModel = frame.camera
        bad = 1.0 - float(np.mean(np.isfinite(frame.depth) & (frame.depth > 0)))
        if bad > p.max_missing_depth:
            raise _TraceFailure(f"depth image {100 * bad:.0f}% missing/NaN: sensor or renderer fault")
        mask, height, depth_ok, plane = self._mask(frame)
        self.last_debug["mask"] = mask
        if mask.sum() < p.min_component_px:
            raise _TraceFailure("no rope pixels found")
        table_depth = float(np.median(frame.depth[depth_ok & ~mask])) if (depth_ok & ~mask).any() \
            else self.config.camera.height
        w = cam.fy * self.config.rope.diameter / max(table_depth - r, 1e-3)  # rope width px
        self.last_debug["width_px"] = w
        self._m_per_px = table_depth / cam.fy

        # Skeleton: smooth the mask a little first to reduce spurs.
        sm = ndi.gaussian_filter(mask.astype(float), p.mask_smooth_px) > 0.5
        # keep small see-through holes between strands (a tight loop) open
        sm &= ~(_fill_small_holes(mask, 10 ** 9) & ~mask & ~_fill_small_holes(mask, p.fill_holes_px))
        sm &= ~self._seethrough
        # Split strands that lie side by side: the height map has a valley between them.
        valley = self._valleys(height, sm, w)
        self.last_debug["valley"] = valley
        sm = sm & ~valley
        hv_ok = mask & np.isfinite(height)
        hs = ndi.gaussian_filter(np.where(hv_ok, height, 0.0), 0.7) / np.maximum(
            ndi.gaussian_filter(hv_ok.astype(float), 0.7), 1e-3)
        hs = np.where(mask, hs, 0.0)
        cut = np.zeros_like(sm)
        if mode == "occlusion":
            # Separate strands at different levels: remove the low pixels next to a
            # strand lying on top. Each under strand then ends at the over strand's
            # side and is re-joined underneath it by an occlusion bridge.
            cut = self._occlusion_cut(hs, sm, w)
            sm = sm & ~cut
        self.last_debug["cut"] = cut
        self._occl = {"mask": mask, "hs": hs, "cut": cut}
        sm = _remove_small(sm, max(int(w * w), 10))
        skel = skeletonize(sm)
        skel, (labels, node_pix, edges, cyc) = _prune_spurs(skel, p.spur_factor * w)
        # Drop tiny isolated skeleton pieces.
        edges = self._drop_tiny_components(node_pix, edges, 2.0 * w)
        self._dist = ndi.distance_transform_edt(sm)
        edges = self._unfold_hairpins(edges, w)
        self.last_debug["skeleton"] = skel
        if cyc > 3 * w:
            raise _TraceFailure(f"closed skeleton loop without endpoints ({cyc} px)")
        if not edges:
            raise _TraceFailure("empty skeleton")

        best = None
        for links in self._t_hypotheses(node_pix, edges, w):
            regions, node_region = self._regions(node_pix, edges, w, links)
            self._pair_regions(regions, edges, w, height)
            res = self._search_trace(regions, node_region, edges, w)
            if res is not None and (best is None or res["cost"] < best["cost"]):
                best = res
                best["regions"] = regions
                best["internal"] = set(self._internal)
            if best is not None and best["cost"] < 0.5:
                break
        self.last_debug["edges"] = edges
        if best is None or best["segments"] is None:
            raise _TraceFailure(best["problems"][0] if best else "no trace")
        regions = best["regions"]
        self._internal = best["internal"]
        self.last_debug["regions"] = regions
        segments, problems, alt = best["segments"], best["problems"], best["rank"]
        self._bridges = best.get("bridges", {})

        # Path pixels (row, col floats) with per-sample region tags.
        px = np.vstack([s["px"] for s in segments])
        tag = np.concatenate([np.full(len(s["px"]), (-2 if s.get("occl") else -1) if s["region"] is None
                                      else s["region"]) for s in segments])
        keep = np.r_[True, np.linalg.norm(np.diff(px, axis=0), axis=1) > 1e-6]
        px, tag = px[keep], tag[keep]
        if len(px) < 5:
            raise _TraceFailure("traced path too short")

        centerline, ou_notes = self._lift(px, tag, regions, height, plane, cam, w, r)
        L = arc_length(centerline)[-1]
        Lrope = self.config.rope.length
        if abs(L - Lrope) > p.length_tolerance * Lrope:
            problems.append(f"path length {L:.3f} m vs rope {Lrope:.3f} m")
        elif L < (1.0 - p.short_path_tolerance) * Lrope:
            # A path through a knot that is clearly shorter than the rope has almost
            # always cut a corner (a wrong pairing skipped part of a loop).
            problems.append(f"path {1000 * (Lrope - L):.0f} mm shorter than the rope")
        n_br, br_problem = self._bridge_crossings(px, tag)
        if br_problem:
            problems.append(br_problem)
        n_expected = sum(R.n_cross for R in regions) + n_br
        diag = planar_diagram(centerline)
        notes = ([f"non-greedy pairing (rank {alt})"] if alt else []) + [
            f"image_crossings={n_expected}", f"crossings={len(diag.crossings)}", f"length={L:.3f}"] + ou_notes
        max_rank = p.max_pairing_rank if mode == "junction" else 0
        if alt and alt > max_rank:
            # The straightest consistent pairings were rejected; a far-down-the-list
            # pairing is almost always a wrong guess.
            problems.append(f"only an unlikely branch pairing fits (rank {alt})")
        prior = {n_.split(":")[0] for n_ in ou_notes if n_.endswith("-prior")}  # bigon ends set jointly
        dzs = [float(n_.split("dz=")[1][:-2]) for n_ in ou_notes
               if "dz=" in n_ and n_.split(".")[0] not in prior]
        if dzs and min(dzs) < 1000 * p.ou_min_evidence:
            problems.append(f"over/under evidence too weak ({min(dzs):.1f} mm)")
        if any("ou-uncertain" in n_ for n_ in ou_notes):
            problems.append("over/under not measurable at a crossing")
        for R in regions:
            if R.link is not None and R.mode() == "x" and _cumlen(R.link[2])[-1] > p.merge_t_factor * w:
                problems.append("long band with an odd number of crossings (1 or 3?)")
                break
        if len(diag.crossings) != n_expected:
            problems.append(f"traced path has {len(diag.crossings)} crossings, image shows {n_expected}")
        self.last_debug.update(path_px=px, tag=tag, centerline=centerline)
        if problems:
            return Observation(diagram=diag, source="camera", valid=False, notes="; ".join(problems + notes))
        return Observation(diagram=diag, source="camera", valid=True, notes="; ".join(notes))

    # ------------------------------------------------------- graph steps ----
    @staticmethod
    def _drop_tiny_components(node_pix, edges, min_len):
        # union-find over nodes
        parent = list(range(len(node_pix)))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for e in edges:
            parent[find(e.a)] = find(e.b)
        tot: dict = {}
        for e in edges:
            tot[find(e.a)] = tot.get(find(e.a), 0.0) + e.length
        return [e for e in edges if tot[find(e.a)] >= min_len]

    def _t_hypotheses(self, node_pix, edges, w, max_hyp: int = 8) -> list:
        """Candidate sets of T-junction pairs to merge into X crossings.

        After merging junctions joined by very short edges, remaining T junctions
        (3 branches) are usually halves of a shallow X that the skeleton split, or a
        rope end touching another strand. Each hypothesis is a set of edges joining
        two T's; the most pairs / shortest links come first."""
        p = self.p
        regions, _ = self._regions(node_pix, edges, w, [])
        reg_of = {}
        for ri, R in enumerate(regions):
            for nd in R.nodes:
                reg_of[nd] = ri
        cands = []
        for ei, e in enumerate(edges):
            if ei in self._internal or e.a == e.b:
                continue
            ra, rb = reg_of.get(e.a), reg_of.get(e.b)
            if ra is None or rb is None or ra == rb:
                continue
            if len(regions[ra].ends) == 3 and len(regions[rb].ends) == 3 and (
                    e.length <= p.merge_t_factor * w
                    or (e.length <= p.band_max_factor * w and self._doubled(e.chain, w))):
                cands.append((ei, ra, rb, e.length))
        cands = sorted(cands, key=lambda c: c[3])[:12]
        out = []

        def rec(k, used, chosen, total):
            out.append((len(chosen), total, list(chosen)))
            for j in range(k, len(cands)):
                ei, ra, rb, L = cands[j]
                if ra in used or rb in used:
                    continue
                chosen.append(ei)
                rec(j + 1, used | {ra, rb}, chosen, total + L)
                chosen.pop()
                if len(out) > 400:
                    return

        rec(0, frozenset(), [], 0.0)
        out.sort(key=lambda o: (-o[0], o[1]))
        return [o[2] for o in out[:max_hyp]]

    def _unfold_hairpins(self, edges, w):
        """A rope folded back on itself with touching legs shows up as ONE skeleton
        branch, about two rope widths wide, ending in a dead end. The rope has only two
        ends, so while there are more than two dead ends, the widest such branches are
        replaced by a loop (two parallel legs joined at the fold)."""
        p = self.p
        n_nodes = max([max(e.a, e.b) for e in edges] + [0]) + 1
        cnt = _incident_count(n_nodes, edges)
        n_term = int(np.sum(cnt == 1))
        if n_term <= 2:
            return edges
        cands = []
        for ei, e in enumerate(edges):
            if e.a == e.b:
                continue
            if cnt[e.b] == 1 and cnt[e.a] >= 3:
                ch = e.chain
            elif cnt[e.a] == 1 and cnt[e.b] >= 3:
                ch = e.chain[::-1]
            else:
                continue
            # ch runs junction -> tip; width over the part away from the junction
            cl = _cumlen(ch.astype(float))
            sel = (cl > 1.0 * w) & (cl < cl[-1] - 0.3 * w)
            if sel.sum() < 3:
                continue
            width = 2.0 * self._dist[ch[sel, 0], ch[sel, 1]]
            ratio = float(np.median(width)) / w
            if ratio > p.hairpin_width:
                cands.append((ratio, ei, ch))
        cands.sort(key=lambda c: -c[0])
        edges = list(edges)
        for ratio, ei, ch in cands:
            if n_term <= 2:
                break
            c = ch.astype(float)
            sm_c = ndi.gaussian_filter1d(c, 2.0, axis=0, mode="nearest")
            t = np.gradient(sm_c, axis=0)
            t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
            nrm = np.stack([-t[:, 1], t[:, 0]], 1)
            cl = _cumlen(c)
            off = 0.5 * w * np.clip(cl / max(w, 1.0), 0.0, 1.0)[:, None]
            leg1 = c + off * nrm
            leg2 = c - off * nrm
            loop = np.vstack([leg1, leg2[::-1]])
            loop = np.round(loop).astype(int)
            H, W = self._dist.shape
            loop[:, 0] = np.clip(loop[:, 0], 0, H - 1)
            loop[:, 1] = np.clip(loop[:, 1], 0, W - 1)
            j = edges[ei].a if cnt[edges[ei].a] >= 3 else edges[ei].b
            edges[ei] = _Edge(j, j, loop)
            n_term -= 1
            self.last_debug.setdefault("hairpins", []).append(round(ratio, 2))
        return edges

    def _doubled(self, chain: np.ndarray, w: float) -> bool:
        """Does this skeleton edge carry two strands (stacked: ~2 diameters high, or
        side by side: ~2 widths wide) along most of its length?"""
        d = self.config.rope.diameter
        rr, cc = chain[:, 0], chain[:, 1]
        hs = self._occl["hs"][rr, cc]
        wide = 2.0 * self._dist[rr, cc]
        frac = np.mean((hs > 1.5 * d) | (wide > 1.6 * w))
        return bool(frac > 0.7)

    def _regions(self, node_pix, edges, w, links=()):
        p = self.p
        n = len(node_pix)
        cnt = _incident_count(n, edges)
        parent = list(range(n))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        ext = {i: int(cnt[i]) for i in range(n)}
        internal = set()

        def merge(ei):
            e = edges[ei]
            ra, rb = find(e.a), find(e.b)
            parent[ra] = rb
            ext[rb] = ext[ra] + ext[rb] - 2
            internal.add(ei)

        # 1. Junctions joined by a very short edge are one junction (if <= 4 branches).
        order = sorted(range(len(edges)), key=lambda i: edges[i].length)
        for ei in order:
            e = edges[ei]
            if e.a == e.b or cnt[e.a] < 3 or cnt[e.b] < 3:
                continue
            ra, rb = find(e.a), find(e.b)
            if ra != rb and e.length <= p.merge_factor * w and ext[ra] + ext[rb] - 2 <= 4:
                merge(ei)
        # 2. Remaining T junctions (3 branches) are halves of X crossings that the
        #    skeleton split apart (shallow crossing angle), unless they are a rope end
        #    touching another strand. The rope has 2 ends, so pair up T's joined by an
        #    edge: as many pairs as possible, then shortest total edge length.
        applied = []
        for ei in links:
            e = edges[ei]
            if find(e.a) != find(e.b):
                merge(ei)
                applied.append(ei)
        groups: dict = {}
        for i in range(n):
            if cnt[i] >= 2:
                groups.setdefault(find(i), []).append(i)
        regions = []
        node_region = {}
        for g, nodes in groups.items():
            pix = [node_pix[i] for i in nodes]
            for ei in internal:
                if find(edges[ei].a) == g:
                    pix.append(edges[ei].chain)
            pix = np.vstack(pix)
            R = _Region(nodes=nodes, pixels=pix, center=pix.mean(0))
            for ei in applied:
                if find(edges[ei].a) == g:
                    ch = edges[ei].chain.astype(float)
                    R.link = (ch[0], ch[-1], ch)
            for i in nodes:
                node_region[i] = len(regions)
            regions.append(R)
        for ei, e in enumerate(edges):
            if ei in internal:
                continue
            for side, nid in ((0, e.a), (1, e.b)):
                if nid in node_region:
                    regions[node_region[nid]].ends.append((ei, side))
        self._internal = internal
        return regions, node_region

    def _outward_chain(self, R: _Region, e: _Edge, side: int) -> np.ndarray:
        """Edge pixels ordered from the region outward, trimmed near the region core."""
        ch = e.chain if side == 0 else e.chain[::-1]
        d = np.min(np.linalg.norm(ch[:, None, :] - R.pixels[None, :, :], axis=2), axis=1)
        trim = self.p.trim_factor * self._w
        first = int(np.argmax(d >= trim)) if np.any(d >= trim) else len(ch) - 1
        return ch[first:].astype(float)

    def _edge_px(self, regions, ei: int, side: int) -> np.ndarray:
        """Pixels of edge `ei` ordered starting at `side`, trimmed near region cores."""
        e = self._edges[ei]
        full = (e.chain if side == 0 else e.chain[::-1]).astype(float)
        trim = self.p.trim_factor * self._w
        keep = np.ones(len(full), bool)
        for sd, pos in ((side, 0), (1 - side, len(full) - 1)):
            if (ei, sd) in self._end_ids:
                R = regions[self._end_ids[(ei, sd)][0]]
                d = np.min(np.linalg.norm(full[:, None, :] - R.pixels[None, :, :], axis=2), axis=1)
                near = d < trim
                # only trim the contiguous run touching this end
                if pos == 0:
                    k = int(np.argmax(~near)) if np.any(~near) else len(full)
                    keep[:k] = False
                else:
                    k = int(np.argmax(~near[::-1])) if np.any(~near) else len(full)
                    keep[len(full) - k:] = False
        if not keep.any():
            mid = len(full) // 2
            keep[mid] = True
        return full[keep]

    def _pair_regions(self, regions, edges, w, height):
        self._w = w
        p = self.p
        d_rope = self.config.rope.diameter
        H, W = height.shape
        for R in regions:
            R.dirs, R.end_pos = [], []
            for ei, side in R.ends:
                ch = self._outward_chain(R, edges[ei], side)
                cl = _cumlen(ch)
                if len(ch) >= 2 and cl[-1] >= 3:
                    i1 = int(np.searchsorted(cl, min(p.dir_len_px, cl[-1])))
                    i1 = min(max(i1, 1), len(ch) - 1)
                    d = ch[i1] - ch[0]
                else:
                    full = edges[ei].chain if side == 0 else edges[ei].chain[::-1]
                    d = full[-1] - R.center
                nrm = np.linalg.norm(d)
                R.dirs.append(d / nrm if nrm > 0 else np.array([1.0, 0.0]))
                R.end_pos.append(ch[0] if len(ch) else R.center)
            R.end_node, R.end_side = [], []
            if R.link is not None:
                n1, n2, _ = R.link
                u = n2 - n1
                u = u / max(np.linalg.norm(u), 1e-9)
                for pos in R.end_pos:
                    R.end_node.append(0 if np.linalg.norm(pos - n1) <= np.linalg.norm(pos - n2) else 1)
                # Side of each branch: at each band end, order its two branches by the
                # angle measured from the band direction (cyclic order around the node).
                # At n1 the branch met first counter-clockwise from the band is side +1;
                # at n2 it is the one met last (mirror image), so that a strand that
                # stays on one side of the band has the same label at both ends.
                R.end_side = [0] * len(R.end_pos)
                for node, b_in in ((0, u), (1, -u)):
                    ks = [k for k in range(len(R.end_pos)) if R.end_node[k] == node]
                    th = []
                    for k in ks:
                        d = R.dirs[k]
                        a = np.arctan2(b_in[0] * d[1] - b_in[1] * d[0], b_in @ d) % (2 * np.pi)
                        th.append(a)
                    order = [ks[i] for i in np.argsort(th)]
                    if node == 1:
                        order = order[::-1]
                    for rank, k in enumerate(order):
                        R.end_side[k] = 1 if rank == 0 else -1
            # Height evidence: a crossing shows a rope top ~2 diameters high in the core.
            rr = np.clip(R.pixels[:, 0], 0, H - 1)
            cc = np.clip(R.pixels[:, 1], 0, W - 1)
            core = np.zeros((H, W), bool)
            core[rr, cc] = True
            core = ndi.binary_dilation(core, iterations=max(int(round(w / 2)), 1))
            hv = height[core]
            hv = hv[np.isfinite(hv)]
            R.core_top = float(np.percentile(hv, 90)) if len(hv) else np.nan
            R.looks_crossing = bool(np.isfinite(R.core_top) and R.core_top > 1.5 * d_rope)
            R.options = self._best_matching(R)
            R.pairing = R.options[0][1] if R.options else {}

    @staticmethod
    def _best_matching(R: _Region) -> list:
        m = len(R.ends)
        if m < 2:
            return []
        D = np.array(R.dirs)
        Wt = -(D @ D.T)  # 1 when straight through
        options = []
        idx = list(range(m))
        leave_out = [None] if m % 2 == 0 else idx

        def matchings(items):
            if not items:
                yield []
                return
            a = items[0]
            for k in range(1, len(items)):
                b = items[k]
                rest = items[1:k] + items[k + 1:]
                for mm in matchings(rest):
                    yield [(a, b)] + mm

        for lo in leave_out:
            items = [i for i in idx if i != lo]
            for mm in matchings(items):
                score = 0.0
                bad = False
                for a, b in mm:
                    if R.ends[a][0] == R.ends[b][0]:
                        bad = True  # both ends of one edge -> closed cycle
                    score += Wt[a, b]
                if bad:
                    continue
                pairing = {}
                for a, b in mm:
                    pairing[a] = b
                    pairing[b] = a
                if m == 4 and R.link is not None:
                    # Two strands go through the band: each pair joins n1 to n2.
                    if any(R.end_node[a] == R.end_node[b] for a, b in mm):
                        score -= 2.0
                elif m == 4:
                    # Branch attachment points in cyclic order around the center: a
                    # crossing pairs opposite branches, two touching strands pair
                    # neighbours. The height in the core says which one it is.
                    ang = [np.arctan2(*(R.end_pos[i] - R.center)) for i in range(4)]
                    order = list(np.argsort(ang))
                    opposite = pairing[order[0]] == order[2]
                    if opposite == R.looks_crossing:
                        score += 2.0
                options.append((score, pairing))
        options.sort(key=lambda x: -x[0])
        return options

    def _check(self, regions, edges, segments) -> list:
        problems = []
        for i, R in enumerate(regions):
            if len(R.ends) >= 4 and R.visits != len(R.pairing) // 2:
                problems.append(f"crossing region {i} visited {R.visits}x")
            if R.link is not None and len(R.ends) == 4 and any(
                    R.end_node[a] == R.end_node[b] for a, b in R.pairing.items()):
                problems.append(f"band of region {i} not followed")
        used = {sg["edge"] for sg in segments if sg["edge"] is not None}
        unused_len = sum(e.length for i, e in enumerate(edges) if i not in used and i not in self._internal)
        if unused_len > 3 * self._w:
            problems.append(f"{unused_len:.0f} px of skeleton not on the traced path")
        return problems

    def _search_trace(self, regions, node_region, edges, w, max_combos: int = 60):
        """Try branch pairings (best total straightness first). Each complete trace is
        scored: problems (crossing region not crossed twice, skeleton left over),
        crossing count of the traced path vs crossing regions, path length vs the
        known rope length, and lost straightness. Returns the cheapest."""
        opts = [R.options[:3] if R.options else [(0.0, {})] for R in regions]
        combos = list(itertools.islice(itertools.product(*[range(len(o)) for o in opts]), 20000))
        tot = [sum(opts[i][k][0] for i, k in enumerate(c)) for c in combos]
        order = np.argsort(-np.array(tot)) if combos else []
        best = None
        Lrope = self.config.rope.length
        for rank, ci in enumerate(order[:max_combos]):
            combo = combos[ci]
            for i, k in enumerate(combo):
                regions[i].pairing = opts[i][k][1]
            try:
                segments = self._trace(regions, node_region, edges, w)
            except _TraceFailure as exc:
                if best is None:
                    best = {"cost": 1e9, "segments": None, "problems": [str(exc)], "rank": rank}
                continue
            problems = self._check(regions, edges, segments)
            n_cross = sum(R.n_cross for R in regions)
            px = np.vstack([sg["px"] for sg in segments])
            L = _cumlen(px)[-1] * self._m_per_px
            sub = px[:: 2] if len(px) > 4 else px
            n_diag = len(planar_diagram(np.c_[sub, np.zeros(len(sub))]).crossings)
            cost = (100.0 * len(problems) + 5.0 * abs(n_diag - n_cross)
                    + abs(L - Lrope) / (0.05 * Lrope) + (tot[order[0]] - tot[ci]) + self._bridge_cost)
            if best is None or cost < best["cost"]:
                best = {"cost": cost, "segments": segments, "problems": problems, "rank": rank,
                        "pairings": [dict(R.pairing) for R in regions]}
            if cost < 0.5:
                break
        if best is not None and best.get("pairings"):
            for R, pr in zip(regions, best["pairings"]):
                R.pairing = pr
            # recompute visit counts for the chosen pairing
            best["segments"] = self._trace(regions, node_region, edges, w)
        return best

    def _trace(self, regions, node_region, edges, w):
        """Walk the rope from a terminal end to the other; returns path segments."""
        internal = self._internal
        self._bridges = {}
        self._bridge_occluded = {}
        self._term_dir = {}
        self._bridge_cost = 0.0
        self._edges = edges
        self._end_ids = {}
        for ri, R in enumerate(regions):
            for k, end in enumerate(R.ends):
                self._end_ids[end] = (ri, k)
        # Terminals: endpoint nodes (degree 1) and unpaired region ends.
        cnt = _incident_count(max([max(e.a, e.b) for e in edges]) + 1, edges)
        terminals = []  # (edge_id, side) with that side at a terminal
        for ei, e in enumerate(edges):
            if ei in internal:
                continue
            for side, nid in ((0, e.a), (1, e.b)):
                if nid not in node_region and cnt[nid] == 1:
                    terminals.append((ei, side))
        for ri, R in enumerate(regions):
            for k in range(len(R.ends)):
                if k not in R.pairing:
                    terminals.append(R.ends[k])
        if len(terminals) > 2:
            terminals = self._bridge_gaps(terminals, edges, regions, node_region, w)
        if len(terminals) != 2:
            self.last_debug["edges"] = edges
            raise _TraceFailure(f"expected 2 rope ends, found {len(terminals)}")

        # Choose the start terminal: arbitrary but deterministic (top-most first pixel).
        def term_px(t):
            e = edges[t[0]]
            return e.chain[0] if t[1] == 0 else e.chain[-1]

        terminals.sort(key=lambda t: (term_px(t)[0], term_px(t)[1]))
        cur = terminals[0]
        segments = []
        seen_edges = set()
        for R in regions:
            R.visits = 0
        max_steps = 4 * len(edges) + 10
        for _ in range(max_steps):
            ei, side = cur
            if ei in seen_edges:
                raise _TraceFailure("path revisits a skeleton edge (loop)")
            seen_edges.add(ei)
            e = edges[ei]
            far = (ei, 1 - side)
            ch = self._edge_px(regions, ei, side)
            segments.append({"px": ch, "edge": ei, "region": None})
            if far in self._bridges:
                nxt = self._bridges[far]
                a = ch[-1]
                e2 = edges[nxt[0]]
                b = (e2.chain[0] if nxt[1] == 0 else e2.chain[-1]).astype(float)
                gap = np.linalg.norm(b - a)
                n = max(int(gap * 1.2), 2)
                da, db = self._term_dir[far], self._term_dir[nxt]
                br = _hermite(a, da * 0.5 * gap, b, -db * 0.5 * gap, n + 1)[1:-1]
                occl = self._bridge_occluded.get(far, False)
                segments.append({"px": br, "edge": None, "region": None, "occl": occl})
                cur = nxt
                continue
            if far not in self._end_ids:
                break  # reached an endpoint
            ri, k = self._end_ids[far]
            R = regions[ri]
            if k not in R.pairing:
                break  # rope end inside a junction region
            k2 = R.pairing[k]
            R.visits += 1
            nxt = R.ends[k2]
            # Bridge through the region with a Hermite curve.
            a = ch[-1]
            d_in = -R.dirs[k]
            b = self._edge_px(regions, nxt[0], nxt[1])[0]
            d_out = R.dirs[k2]
            gap = np.linalg.norm(b - a)
            n = max(int(gap * 1.5), 3)
            mode = R.mode()
            if R.link is not None and R.end_node[k] != R.end_node[k2]:
                # Both strands run along the band. Offset this strand to the side
                # opposite its entry side: in a bigon the strands then cross at both
                # ends of the band; for touching strands, use the entry side instead.
                n1, n2, band = R.link
                ch_b = band if R.end_node[k] == 0 else band[::-1]
                u = (n2 - n1) / max(np.linalg.norm(n2 - n1), 1e-9)
                nrm = np.array([-u[1], u[0]])
                if mode == "bigon":
                    prof = np.full(len(ch_b), -R.end_side[k], float)
                elif mode == "x":  # enter on one side, leave on the other: cross mid-way
                    prof = np.linspace(R.end_side[k], R.end_side[k2], len(ch_b))
                else:  # touching strands stay on their side
                    prof = np.full(len(ch_b), R.end_side[k], float)
                mid = ch_b + prof[:, None] * 0.25 * w * nrm[None, :]
                pts = np.vstack([a, mid, b])
                cl = _cumlen(pts)
                uu = np.arange(0, cl[-1], 1.0)[1:]
                br = np.stack([np.interp(uu, cl, pts[:, j]) for j in range(2)], 1)
            else:
                # Crossing regions: (nearly) straight chords, so that two passes paired
                # with opposite branches always intersect; elsewhere a smooth Hermite.
                tscale = 0.3 * gap if R.is_crossing else gap
                br = _hermite(a, d_in * tscale, b, d_out * tscale, n)[1:-1]
            segments.append({"px": br, "edge": None, "region": ri if R.is_crossing else None})
            cur = nxt
        else:
            raise _TraceFailure("tracing did not terminate")
        return segments

    @staticmethod
    def _bridge_crossings(px: np.ndarray, tag: np.ndarray):
        """Crossings of the traced pixel path that involve an occlusion bridge."""
        if not np.any(tag == -2):
            return 0, ""
        from knotbot.topology.diagram import segment_intersections
        n = 0
        runs_hit = set()
        seg_tag = np.minimum(tag[:-1], tag[1:])
        for i, j, _, _ in segment_intersections(px):
            if seg_tag[i] == -2 or seg_tag[j] == -2:
                n += 1
                runs_hit.add(i if seg_tag[i] == -2 else j)
        # every bridge must pass under something
        idx = np.where(tag == -2)[0]
        runs = np.split(idx, np.where(np.diff(idx) > 1)[0] + 1)
        lonely = sum(1 for rr in runs if not any(rr[0] - 1 <= k <= rr[-1] for k in runs_hit))
        return n, (f"{lonely} occlusion bridge(s) cross nothing" if lonely else "")

    def _occlusion_cut(self, hs: np.ndarray, mask: np.ndarray, w: float) -> np.ndarray:
        """Low mask pixels (rope at table level) touching a much higher rope pixel."""
        p = self.p
        d = self.config.rope.diameter
        hm = np.where(mask, hs, -1.0)
        hmax = ndi.maximum_filter(hm, size=3)
        cut = mask & (hs < p.cut_low * d) & (hmax > p.cut_high * d) & (hmax - hs > p.cut_step)
        # 2 px wide on the low side
        cut2 = ndi.binary_dilation(cut, structure=np.ones((3, 3), bool)) & mask & (hs < p.cut_low * d)
        return cut | cut2

    def _bridge_gaps(self, terminals, edges, regions, node_region, w):
        """Join rope pieces across gaps: a strand hidden under another one (occlusion)
        or a small break in the mask. Terminals whose tip runs into more rope are
        'occluded' and should be paired; tips that end on the table are rope ends.
        Picks the pairing (leaving exactly two terminals unpaired, if possible) with the
        lowest cost: gap length, facing directions, support by the rope mask."""
        p = self.p
        self._bridges = {}
        self._bridge_occluded = {}
        info = getattr(self, "_occl", None)
        H, W = info["mask"].shape if info else (0, 0)
        pts, dirs, occl = [], [], []
        for ei, side in terminals:
            e = edges[ei]
            ch = e.chain if side == 1 else e.chain[::-1]  # ordered toward the terminal
            ch = ch.astype(float)
            cl = _cumlen(ch[::-1])
            j = int(np.searchsorted(cl, min(p.dir_len_px, cl[-1]))) if len(ch) > 1 else 0
            dvec = ch[-1] - ch[::-1][min(j, len(ch) - 1)]
            nrm = np.linalg.norm(dvec)
            dvec = dvec / nrm if nrm > 0 else np.zeros(2)
            pts.append(ch[-1])
            dirs.append(dvec)
            # does the rope continue (under something) beyond the tip?
            o = False
            if info is not None:
                run = 0
                for t in np.arange(1.0, 1.6 * w + 4, 1.0):
                    q = np.round(ch[-1] + t * dvec).astype(int)
                    if not (0 <= q[0] < H and 0 <= q[1] < W):
                        break
                    if info["cut"][q[0], q[1]]:
                        o = True
                        break
                    if not info["mask"][q[0], q[1]]:
                        break
                    run += 1
                o = o or run > 0.9 * w + 2
            occl.append(o)
        self._term_dir = {t: dirs[k] for k, t in enumerate(terminals)}
        self.last_debug["terminals"] = [(pts[k], dirs[k], occl[k]) for k in range(len(terminals))]
        n = len(terminals)
        cand = {}
        for i, j in itertools.combinations(range(n), 2):
            if terminals[i][0] == terminals[j][0]:
                continue
            v = pts[j] - pts[i]
            dist = np.linalg.norm(v)
            maxd = (p.max_occl_bridge_factor if (occl[i] and occl[j]) else p.max_bridge_factor) * w
            if dist == 0 or dist > maxd:
                continue
            u = v / dist
            fi, fj = dirs[i] @ u, -dirs[j] @ u
            if min(fi, fj) < 0.35:
                continue
            support = 1.0
            hidden = False
            if info is not None:
                k = max(int(dist), 2)
                q = np.round(pts[i][None] + np.linspace(0, 1, k)[:, None] * v[None]).astype(int)
                q[:, 0] = np.clip(q[:, 0], 0, H - 1)
                q[:, 1] = np.clip(q[:, 1], 0, W - 1)
                support = float(info["mask"][q[:, 0], q[:, 1]].mean())
                hidden = bool(np.max(info["hs"][q[:, 0], q[:, 1]]) > p.cut_high * self.config.rope.diameter)
                if dist > p.max_bridge_factor * w and (support < 0.7 or not hidden):
                    continue
            cost = dist / w * 0.15 + (1 - fi) + (1 - fj) + 0.8 * (1 - support)
            cand[(i, j)] = (cost, hidden)
        self.last_debug["bridge_cand"] = dict(cand)
        # unpaired cost: free ends are cheap, occluded tips expensive
        unp = [0.0 if not occl[k] else 2.5 for k in range(n)]
        best = [np.inf, None]
        want_unpaired = 2 if n % 2 == 0 else 1
        order = list(range(n))

        def rec(rest, chosen, cost, n_unp):
            if cost >= best[0]:
                return
            if not rest:
                if n_unp == want_unpaired or (n_unp < want_unpaired):
                    best[0], best[1] = cost, list(chosen)
                return
            a = rest[0]
            rest2 = rest[1:]
            for b in rest2:
                key = (min(a, b), max(a, b))
                if key in cand:
                    chosen.append(key)
                    rec([x for x in rest2 if x != b], chosen, cost + cand[key][0], n_unp)
                    chosen.pop()
            if n_unp < want_unpaired:
                rec(rest2, chosen, cost + unp[a], n_unp + 1)

        if n <= 14:
            rec(order, [], 0.0, 0)
        used = set()
        self._bridge_cost = sum(cand[k][0] + p.bridge_penalty for k in (best[1] or []))
        for i, j in best[1] or []:
            used |= {i, j}
            self._bridges[terminals[i]] = terminals[j]
            self._bridges[terminals[j]] = terminals[i]
            self._bridge_occluded[terminals[i]] = cand[(i, j)][1]
            self._bridge_occluded[terminals[j]] = cand[(i, j)][1]
        return [t for k, t in enumerate(terminals) if k not in used]

    # ----------------------------------------------------------- heights ----
    def _lift(self, px, tag, regions, height, plane, cam: CameraModel, w, r):
        p = self.p
        H, W = height.shape
        rows = np.clip(np.round(px[:, 0]).astype(int), 1, H - 2)
        cols = np.clip(np.round(px[:, 1]).astype(int), 1, W - 2)
        # Rope-top height: robust local max-ish (75th percentile of a 3x3 window).
        win = np.stack([height[rows + dr, cols + dc] for dr in (-1, 0, 1) for dc in (-1, 0, 1)], 1)
        top = np.nanpercentile(np.where(np.isfinite(win), win, np.nan), 75, axis=1)
        top = np.where(np.isfinite(top), top, 2 * r)
        top = ndi.median_filter(top, size=5, mode="nearest")
        zc = np.clip(top - r, r, None)
        s_px = _cumlen(px)
        notes = []
        # Occlusion bridges: the hidden strand lies on the table, the strand over it
        # is at least one diameter up.
        br = tag == -2
        if br.any():
            zc[br] = r
            from scipy.spatial import cKDTree
            near = cKDTree(px[br]).query(px[~br], distance_upper_bound=0.8 * w)[0] < np.inf
            idx = np.where(~br)[0][near]
            zc[idx] = np.maximum(zc[idx], 2.2 * r)
        # Over / under per crossing region.
        for ri, R in enumerate(regions):
            if not R.is_crossing:
                continue
            idx = np.where(tag == ri)[0]
            if len(idx) == 0:
                continue
            # split region-tagged samples into passes (contiguous runs)
            runs = np.split(idx, np.where(np.diff(idx) > 1)[0] + 1)
            if len(runs) != 2:
                notes.append(f"region {ri}: {len(runs)} passes")
                continue
            if R.mode() == "bigon":
                centers = [R.link[0], R.link[1]]
                band_m = _cumlen(R.link[2])[-1] * self._m_per_px
                rad = min(p.under_radius, 0.45 * band_m)
            else:
                centers = [R.center]
                rad = p.under_radius
            all_passes, diffs = [], []
            for ci, center in enumerate(centers):
                passes, scores = self._pass_scores(px, s_px, top, runs, center, w)
                all_passes.append(passes)
                diffs.append(scores[0] - scores[1] if np.all(np.isfinite(scores)) else np.nan)
            overs = [0 if not np.isfinite(d) or d >= 0 else 1 for d in diffs]
            if len(centers) == 2:
                # Collapsed bigon: decide jointly. Where the strands swap places on top
                # (twisted bigon, as in an overhand) the band height dips mid-way.
                twisted = self._band_dips(R.link[2], height, w)
                d0 = 0.0 if not np.isfinite(diffs[0]) else diffs[0]
                d1 = 0.0 if not np.isfinite(diffs[1]) else diffs[1]
                if min(abs(d0), abs(d1)) < p.ou_confident:
                    # One end is ambiguous: let the confident end decide, and the band
                    # profile say whether the other end has the same strand on top.
                    if twisted:  # over strand differs: maximize d0 - d1
                        o0 = 0 if d0 - d1 >= 0 else 1
                        overs = [o0, 1 - o0]
                    else:  # same strand on top at both ends
                        o0 = 0 if d0 + d1 >= 0 else 1
                        overs = [o0, o0]
                    notes.append(f"x{ri}:bigon{'-twisted' if twisted else ''}-prior")
            for ci, center in enumerate(centers):
                notes.append(f"x{ri}.{ci}:dz={1000 * abs(diffs[ci]):.1f}mm" if np.isfinite(diffs[ci])
                             else f"x{ri}.{ci}:ou-uncertain")
                dc = np.linalg.norm(px - center, axis=1) * self._m_per_px
                for k in range(2):
                    sel = all_passes[ci][k]
                    near = sel[dc[sel] <= rad]
                    if k == overs[ci]:
                        zc[near] = np.maximum(zc[near], 2.2 * r)
                    else:
                        zc[near] = r
        # xy: intersect each pixel ray with the plane at the centerline height.
        uv = np.stack([px[:, 1], px[:, 0]], 1)
        pts = self._ray_plane(cam, uv, zc, plane)
        # Light smoothing, then resample to the output spacing.
        s = arc_length(pts)
        if s[-1] <= 0:
            raise _TraceFailure("degenerate path")
        ds = 0.001
        u = np.arange(0.0, s[-1] + 1e-9, ds)
        dense = np.stack([np.interp(u, s, pts[:, k]) for k in range(3)], 1)
        sig = p.smooth_sigma / ds
        dense[:, :2] = gaussian_filter1d(dense[:, :2], sig, axis=0, mode="nearest")
        # keep the ends where they were (nearest-mode smoothing pulls them in slightly)
        s2 = arc_length(dense)
        n = max(int(round(s2[-1] / p.spacing)), 1) + 1
        u2 = np.linspace(0, s2[-1], n)
        out = np.stack([np.interp(u2, s2, dense[:, k]) for k in range(3)], 1)
        return out, notes

    def _pass_scores(self, px, s_px, top, runs, center, w):
        """Over/under evidence at one crossing: for each of the two passes, the mean
        rope-top height just outside the other strand's footprint, weighted toward
        the crossing. The over strand is still raised there; the under strand lies
        on the table."""
        p = self.p
        passes, mids = [], []
        for run in runs:
            mid = run[int(np.argmin(np.linalg.norm(px[run] - center, axis=1)))]
            sel = np.where(np.abs(s_px - s_px[mid]) <= p.ou_outer_factor * w)[0]
            passes.append(sel)
            mids.append(mid)
        scores = []
        for k in range(2):
            own, other = passes[k], passes[1 - k]
            dmin = np.min(np.linalg.norm(px[own][:, None] - px[other][None], axis=2), axis=1)
            darc = np.abs(s_px[own] - s_px[mids[k]])
            good = (dmin > p.ou_inner_factor * w) & (darc <= p.ou_outer_factor * w)
            hv = top[own][good]
            dg = darc[good]
            wts = np.exp(-(dg - (dg.min() if len(dg) else 0.0)) / (p.ou_decay_factor * w))
            scores.append(float(np.sum(hv * wts) / np.sum(wts)) if len(hv) else np.nan)
        return passes, scores

    def _band_dips(self, band: np.ndarray, height: np.ndarray, w: float) -> bool:
        """True if the rope-top height along a band of two stacked strands drops
        clearly below 'two diameters' in its middle (the strands change places)."""
        H, W = height.shape
        rr = np.clip(np.round(band[:, 0]).astype(int), 1, H - 2)
        cc = np.clip(np.round(band[:, 1]).astype(int), 1, W - 2)
        win = np.stack([height[rr + a, cc + b] for a in (-1, 0, 1) for b in (-1, 0, 1)], 1)
        prof = np.nanmax(np.where(np.isfinite(win), win, -np.inf), axis=1)
        prof = ndi.median_filter(prof, size=3, mode="nearest")
        n = len(prof)
        if n < 6:
            return True
        mid = prof[int(0.2 * n): int(0.8 * n) + 1]
        ends = np.r_[prof[: max(int(0.2 * n), 1)], prof[int(0.8 * n):]]
        d = self.config.rope.diameter
        return bool(np.min(mid) < np.median(ends) - self.p.bigon_dip * d)

    @staticmethod
    def _ray_plane(cam: CameraModel, uv: np.ndarray, zc: np.ndarray, plane) -> np.ndarray:
        """Points on the pixel rays at height zc above the fitted table plane."""
        x = (uv[:, 0] - cam.cx) / cam.fx
        y = (uv[:, 1] - cam.cy) / cam.fy
        dirs = np.stack([x, y, np.ones_like(x)], 1) @ cam.R_wc.T
        o = cam.t_wc
        a, b, c = plane
        # z(λ) = o_z + λ d_z ; want z = a x + b y + c + zc
        num = a * o[0] + b * o[1] + c + zc - o[2]
        den = dirs[:, 2] - a * dirs[:, 0] - b * dirs[:, 1]
        lam = num / den
        return o + lam[:, None] * dirs


class _TraceFailure(Exception):
    pass
