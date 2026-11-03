"""Summarize trial records (JSONL from run_trials) into tables.

    python -m knotbot.eval.summarize runs/main/trials.jsonl [more.jsonl ...] [--paired]
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value for discordant counts b, c."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def load(paths) -> list[dict]:
    out = []
    for p in paths:
        for line in Path(p).read_text().splitlines():
            if line.strip():
                out.append(json.loads(line))
    return out


def condition_key(rec: dict) -> tuple:
    s = rec["spec"]
    lim = s["force_limit"] if s["force_feedback"] else None
    p = s["perception"] + (" + clump planner" if s.get("planner") == "clump" else "")
    p += f", {s.get('knot', 'loose')} knots" + (f" ({s.get('tighten_force'):g} N)" if s.get("knot") == "tight" else "")
    return (p, s["force_feedback"], lim, json.dumps(s.get("overrides", {}), sort_keys=True))


def condition_name(key: tuple) -> str:
    p, ff, lim, ov = key
    name = f"{p}, " + (f"force limit {lim:g} N" if ff else "no force feedback")
    if ov != "{}":
        name += f", {ov}"
    return name


def summarize_group(recs: list[dict]) -> dict:
    valid = [r for r in recs if r.get("status") == "ok"]
    n = len(valid)
    k = sum(r["success"] for r in valid)
    lo, hi = wilson(k, n)
    succ_moves = [r["n_moves"] for r in valid if r["success"]]
    all_moves = [m for r in valid for m in r.get("moves", [])]
    changes = Counter(m["change"] for m in all_moves)
    statuses = Counter(m["status"] for m in all_moves)
    peaks = np.array([m["peak_tension"] for m in all_moves]) if all_moves else np.zeros(0)
    term = Counter(r["termination"] for r in valid)
    false_done = sum(1 for r in valid if r["perceived_done"] and not r["success"])
    tight_min = [m for m in all_moves if m["before"]["knotted"] and m["core_min_during"] is not None
                 and m["core_min_during"] < m["before"]["core"] - 0.01]
    return {
        "n": n,
        "excluded": {s: c for s, c in Counter(r.get("status") for r in recs).items() if s != "ok"},
        "success": k,
        "rate": k / n if n else float("nan"),
        "ci95": (lo, hi),
        "moves_mean": float(np.mean(succ_moves)) if succ_moves else float("nan"),
        "moves_median": float(np.median(succ_moves)) if succ_moves else float("nan"),
        "moves_max": int(max(succ_moves)) if succ_moves else 0,
        "termination": dict(term),
        "false_done": false_done,
        "n_pulls": len(all_moves),
        "pull_status": dict(statuses),
        "pull_change": dict(changes),
        "pulls_tightened_during": len(tight_min),
        "peak_tension_median": float(np.median(peaks)) if len(peaks) else float("nan"),
        "peak_tension_p90": float(np.percentile(peaks, 90)) if len(peaks) else float("nan"),
        "peak_tension_max": float(peaks.max()) if len(peaks) else float("nan"),
        "wall_time_mean": float(np.mean([r["wall_time"] for r in valid])) if valid else float("nan"),
    }


def table(records: list[dict]) -> str:
    groups = defaultdict(list)
    for r in records:
        groups[condition_key(r)].append(r)

    def order(key):
        p, ff, lim, ov = key
        return (ov, p, not ff, lim if lim is not None else -1)

    lines = [
        "| Condition | Trials | Untied | Rate (95% CI) | Moves per success (mean / median / max) "
        "| Robot stopped while still knotted | Pulls stopped at force limit | Slips "
        "| Peak tension median / p90 / max (N) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for key in sorted(groups, key=order):
        s = summarize_group(groups[key])
        ps = s["pull_status"]
        lines.append(
            f"| {condition_name(key)} | {s['n']} | {s['success']} | {100 * s['rate']:.1f}% "
            f"({100 * s['ci95'][0]:.1f}–{100 * s['ci95'][1]:.1f}) | "
            f"{s['moves_mean']:.2f} / {s['moves_median']:.0f} / {s['moves_max']} | {s['false_done']} | "
            f"{ps.get('force_limit', 0)}/{s['n_pulls']} | {ps.get('slip', 0)} | "
            f"{s['peak_tension_median']:.1f} / {s['peak_tension_p90']:.1f} / {s['peak_tension_max']:.1f} |"
        )
    return "\n".join(lines)


def change_table(records: list[dict]) -> str:
    groups = defaultdict(list)
    for r in records:
        groups[condition_key(r)].append(r)
    cats = ["untied", "loosened", "unchanged", "tightened", "reknotted", "unknotted_already"]
    lines = ["| Condition | Pulls | " + " | ".join(cats) + " | Knot core shrank >1 cm during pull |",
             "|---|---|" + "---|" * len(cats) + "---|"]
    for key in sorted(groups, key=lambda k: (k[3], k[0], not k[1], k[2] if k[2] is not None else -1)):
        s = summarize_group(groups[key])
        ch = s["pull_change"]
        lines.append(f"| {condition_name(key)} | {s['n_pulls']} | "
                     + " | ".join(str(ch.get(c, 0)) for c in cats)
                     + f" | {s['pulls_tightened_during']} |")
    return "\n".join(lines)


def paired(records: list[dict]) -> str:
    """Force feedback (each limit) vs no force feedback on the same seeds and perception."""
    by = defaultdict(dict)
    for r in records:
        if r.get("status") != "ok":
            continue
        p, ff, lim, ov = condition_key(r)
        by[(p, ov, ff, lim)][r["spec"]["seed"]] = r["success"]
    lines = ["| Perception | Force limit | Seeds | Both untied | Only with FF | Only without FF | Neither "
             "| McNemar p |", "|---|---|---|---|---|---|---|---|"]
    for (p, ov, ff, lim), res in sorted(by.items(), key=lambda kv: (kv[0][0], kv[0][1], str(kv[0][3]))):
        if not ff:
            continue
        off = by.get((p, ov, False, None))
        if not off:
            continue
        seeds = sorted(set(res) & set(off))
        a = sum(res[s] and off[s] for s in seeds)
        b = sum(res[s] and not off[s] for s in seeds)
        c = sum((not res[s]) and off[s] for s in seeds)
        d = len(seeds) - a - b - c
        lines.append(f"| {p} | {lim:g} N | {len(seeds)} | {a} | {b} | {c} | {d} | {mcnemar_exact(b, c):.3g} |")
    return "\n".join(lines)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    args = ap.parse_args(argv)
    recs = load(args.files)
    print(table(recs))
    print()
    print(change_table(recs))
    print()
    print(paired(recs))


if __name__ == "__main__":
    main()
