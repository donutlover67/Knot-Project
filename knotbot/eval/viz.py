"""Per-move visualization: before / after top views with the move drawn on, plus the force trace.

    python -m knotbot.eval.viz --seed 100003 --perception camera --out runs/viz/100003

Writes move_XX.png for every move and episode.gif stepping through them.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "osmesa")
os.environ.setdefault("PYOPENGL_PLATFORM", os.environ["MUJOCO_GL"])

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from knotbot.core.types import CameraModel  # noqa: E402
from knotbot.eval.run_trials import TrialSpec, make_config, run_trial  # noqa: E402

ARM_COLORS = ("#d95f02", "#1b9e77")


def _cam(cfg) -> CameraModel:
    c = cfg.camera
    return CameraModel.overhead(c.height, c.width_px, c.height_px, c.fovy_deg)


def _px(cam: CameraModel, xyz) -> np.ndarray:
    p = np.atleast_2d(np.asarray(xyz, float))
    if p.shape[1] == 2:
        p = np.c_[p, np.zeros(len(p))]
    return cam.project(p)[0]


def _crop(cam: CameraModel, centerlines, margin_px: int = 40):
    pts = np.vstack([_px(cam, c) for c in centerlines if c is not None])
    x0, y0 = np.maximum(pts.min(0) - margin_px, 0)
    x1, y1 = np.minimum(pts.max(0) + margin_px, [cam.width - 1, cam.height - 1])
    return (x0, x1), (y1, y0)


def draw_move(ax, cam, frame: dict, title: str) -> None:
    ax.imshow(frame["rgb"])
    move = frame["move"]
    obs = frame.get("obs_centerline")
    if obs is not None and len(obs):
        p = _px(cam, obs)
        ax.plot(p[:, 0], p[:, 1], "-", color="yellow", lw=0.8, alpha=0.8, label="perceived rope")
    g = move.pull
    gp = _px(cam, g.xy)[0]
    ax.plot(*gp, "o", ms=8, mfc="none", mec=ARM_COLORS[g.arm], mew=2, label=f"pull (arm {g.arm})")
    end = np.asarray(g.xy) + np.asarray(move.direction) * move.distance
    ep = _px(cam, end)[0]
    ax.annotate("", xy=ep, xytext=gp, arrowprops=dict(arrowstyle="->", color=ARM_COLORS[g.arm], lw=2))
    if move.anchor is not None:
        ap = _px(cam, move.anchor.xy)[0]
        ax.plot(*ap, "s", ms=8, mfc="none", mec=ARM_COLORS[move.anchor.arm], mew=2,
                label=f"anchor (arm {move.anchor.arm})")
    ax.set_title(title, fontsize=9)
    ax.axis("off")


def render_episode(rec: dict, cfg, out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cam = _cam(cfg)
    frames = rec["_frames"]
    xlim, ylim = _crop(cam, [f["centerline"] for f in frames])
    paths = []
    limit = cfg.control.force_limit if cfg.control.use_force_feedback else None
    for i in range(1, len(frames)):
        before, after = frames[i - 1], frames[i]
        m = rec["moves"][i - 1]
        fig, axs = plt.subplots(1, 3, figsize=(14, 4.4), gridspec_kw={"width_ratios": [1, 1, 1.1]})
        b = dict(after)
        b["rgb"] = before["rgb"]
        draw_move(axs[0], cam, b,
                  f"Move {i} before: {m['label']}\nknot core {100 * m['before']['core']:.1f} cm, "
                  f"{m['before']['crossings']} crossings")
        axs[0].set_xlim(*xlim)
        axs[0].set_ylim(*ylim)
        axs[0].legend(fontsize=7, loc="lower left")
        axs[1].imshow(after["rgb"])
        axs[1].set_xlim(*xlim)
        axs[1].set_ylim(*ylim)
        axs[1].axis("off")
        state = "UNTIED" if not m["after"]["knotted"] else f"knot core {100 * m['after']['core']:.1f} cm"
        axs[1].set_title(f"After: {m['status']}, pulled {100 * m['distance_pulled']:.1f} cm\n"
                         f"{state} ({m['change']})", fontsize=9)
        st = np.array(after["steps"]) if after["steps"] else np.zeros((0, 3))
        if len(st):
            t = st[:, 0] - st[0, 0]
            axs[2].plot(t, st[:, 1], color=ARM_COLORS[after["move"].pull.arm], label="pull arm tension")
            if after["move"].anchor is not None:
                axs[2].plot(t, st[:, 2], color=ARM_COLORS[after["move"].anchor.arm], ls="--",
                            label="anchor arm tension")
        if limit is not None:
            axs[2].axhline(limit, color="k", ls=":", lw=1, label=f"limit {limit:g} N")
        axs[2].set_xlabel("time in move (s)")
        axs[2].set_ylabel("filtered load cell (N)")
        axs[2].set_title(f"Peak tension {m['peak_tension']:.1f} N", fontsize=9)
        axs[2].legend(fontsize=7)
        axs[2].grid(alpha=0.3)
        fig.suptitle(f"seed {rec['spec']['seed']}, {rec['spec']['perception']} perception, "
                     + (f"force limit {cfg.control.force_limit:g} N" if limit is not None else "no force feedback"),
                     fontsize=10)
        fig.tight_layout()
        p = out_dir / f"move_{i:02d}.png"
        fig.savefig(p, dpi=90)
        plt.close(fig)
        paths.append(p)
    if paths:
        import imageio.v2 as imageio

        imgs = [imageio.imread(p) for p in paths]
        h = max(im.shape[0] for im in imgs)
        w = max(im.shape[1] for im in imgs)
        imgs = [np.pad(im, ((0, h - im.shape[0]), (0, w - im.shape[1]), (0, 0)), constant_values=255) for im in imgs]
        imageio.mimsave(out_dir / "episode.gif", imgs, duration=1.5, loop=0)
    return paths


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--perception", default="camera", choices=["camera", "oracle"])
    ap.add_argument("--ff", default="on", choices=["on", "off"])
    ap.add_argument("--limit", type=float, default=5.0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    spec = TrialSpec(seed=args.seed, perception=args.perception, force_feedback=args.ff == "on",
                     force_limit=args.limit, record_frames=True)
    rec = run_trial(spec)
    if rec.get("status") != "ok":
        print(rec.get("status"), rec.get("error"), rec.get("traceback", ""))
        return
    paths = render_episode(rec, make_config(spec), Path(args.out))
    print(f"success={rec['success']} moves={rec['n_moves']} -> {len(paths)} images in {args.out}")


if __name__ == "__main__":
    main()
