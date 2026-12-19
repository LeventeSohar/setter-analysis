"""Build the motion report from pre-contact keypoints and approved outcomes."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .features import matrix

HERE = Path(__file__).parent
KEYS = [
    "elbow",
    "wy",
    "wx",
    "span",
    "sx",
    "sy",
    "shoulder",
    "ex",
    "ey",
    "lean",
    "wspan",
    "espan",
]
WINDOWS = [(0, 10), (10, 18), (18, 24), (24, 30)]


def combine(rows, cfg):
    """Reject model disagreement for each feature separately, with no interpolation."""
    y, m = [matrix(rows, model, cfg["score"]) for model in ("yolo", "mp")]
    out = {}
    missing = np.full(len(rows), np.nan)
    center = np.hypot(*(y.get(k, missing) - m.get(k, missing) for k in ("sx", "sy")))
    for k in KEYS:
        limit = cfg["angle_deg" if k in ("elbow", "shoulder") else "distance_px"]
        u, v = y.get(k, missing), m.get(k, missing)
        out[k] = np.where(
            (center <= cfg["center_px"]) & (abs(u - v) <= limit), (u + v) / 2, np.nan
        )
    return y, m, out


def write(path, rows):
    """Write blanks for missing values."""
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    k: ("" if not np.isfinite(v) else round(v, 3))
                    if isinstance(v, float)
                    else v
                    for k, v in row.items()
                }
            )


def plot(out, series):
    """Display every accepted measurement and mark the early comparison interval."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(6, 3, figsize=(14, 10), sharex=True)
    fig.subplots_adjust(
        left=0.16, right=0.975, bottom=0.14, top=0.81, hspace=0.28, wspace=0.23
    )
    ink = "#102f40"
    fig.text(
        0.035,
        0.946,
        "Setter movement before contact",
        fontsize=26,
        weight="bold",
        color=ink,
    )
    fig.text(
        0.035,
        0.902,
        "USA vs Brazil   /   6 approved sets   /   30 frames per rally   /   One second before contact",
        fontsize=14,
        color=ink,
    )
    for j, title in enumerate(
        [
            "Elbow angle  (°)",
            "Wrist height above shoulders  (px)",
            "Projected shoulder width  (px)",
        ]
    ):
        axes[0, j].set_title(title, fontsize=12, weight="bold", pad=14, color=ink)
    for i, (n, zone, m) in enumerate(series):
        color = {"LEFT": "#af440a", "MIDDLE": "#7444ae", "RIGHT": "#006e86"}[zone]
        axes[i, 0].text(
            -0.50,
            0.5,
            f"R{n}   {zone}",
            transform=axes[i, 0].transAxes,
            va="center",
            color=color,
            weight="bold",
            fontsize=13,
        )
        for j, k in enumerate(["elbow", "wy", "span"]):
            ax = axes[i, j]
            ax.axvspan(-1.015, -0.683, color="#e1f1ed")
            ax.set(
                xlim=(-1.015, 0),
                ylim=[(20, 185), (-65, 80), (-2, 52)][j],
                yticks=[[60, 120, 180], [-50, 0, 50], [0, 20, 40]][j],
                xticks=[-1, -0.75, -0.5, -0.25, 0],
            )
            ax.grid(axis="y", color="#d6e0e5")
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0, labelsize=9, colors=ink, pad=4)
            ax.plot(
                np.arange(-30, 0) / 30,
                m[k],
                ".-",
                markersize=6,
                linewidth=1.6,
                color=color,
            )
    fig.text(
        0.16,
        0.078,
        "Seconds relative to contact     /     0 = contact, excluded from analysis",
        fontsize=12,
        color=ink,
        weight="bold",
    )
    fig.text(
        0.16,
        0.037,
        "Shading marks the first 10 frames. Gaps indicate missing or conflicting estimates. A higher elbow angle means a straighter arm.",
        fontsize=10,
        color=ink,
    )
    fig.savefig(out / "movement.png", dpi=155)
    plt.close(fig)


def main():
    """Compute features before joining each rally to its approved direction."""
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("pose-results/motion"))
    p.add_argument("--extract", action="store_true")
    args = p.parse_args()
    out = args.out
    if args.extract:
        from .extract import extract

        extract(out)
    cfg = json.loads((HERE / "settings.json").read_text())
    rows = json.loads((out / "joints.json").read_text())
    with open("corpus/clips.csv") as f:
        labels = {r["clip_id"]: r["set_direction"] for r in csv.DictReader(f)}
    frames, windows, series, checks = [], [], [], []
    for n in range(1, 7):
        a = [r for r in rows if r["rotation"] == n]
        assert [r["offset"] for r in a] == list(range(-30, 0))
        y, m, z = combine(a, cfg)
        clip = a[0]["clip"]
        label = labels[clip]
        assert label in ("LEFT", "MIDDLE", "RIGHT")
        base = {"rotation": n, "clip": clip, "zone": label}
        series.append((n, label, z))
        for i, r in enumerate(a):
            frame = dict(base, frame=r["frame"], offset=r["offset"])
            for prefix, d in [("yolo_", y), ("mp_", m), ("combined_", z)]:
                for k in KEYS + ["wn", "en"]:
                    if prefix == "combined_" and k in ("wn", "en"):
                        continue
                    frame[prefix + k] = float(d[k][i]) if k in d else np.nan
            frames.append(frame)
        for i, j in WINDOWS:
            w = dict(base, start_frame_offset=i - 30, last_frame_offset=j - 31)
            for k in KEYS:
                v = z[k][i:j]
                count = int(np.isfinite(v).sum())
                w[k] = float(np.nanmedian(v)) if count >= cfg["min_frames"] else np.nan
                w[k + "_n"] = count
            windows.append(w)
        for score in [0.4, 0.5, 0.7]:
            for limit in [10, 20, 30]:
                v = combine(a, dict(cfg, score=score, angle_deg=limit))[2]["elbow"][:10]
                count = int(np.isfinite(v).sum())
                checks.append(
                    dict(
                        base,
                        score=score,
                        tolerance=limit,
                        frames=count,
                        early_elbow=float(np.nanmedian(v))
                        if count >= cfg["min_frames"]
                        else np.nan,
                    )
                )
    write(out / "frames.csv", frames)
    write(out / "windows.csv", windows)
    write(out / "sensitivity.csv", checks)
    plot(out, series)


if __name__ == "__main__":
    main()
