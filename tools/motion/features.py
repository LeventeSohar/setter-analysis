"""Symmetric arm measurements in image coordinates."""

import numpy as np


def angle(u, v):
    """Unsigned 2D included angle, in degrees."""
    norm = np.linalg.norm(u) * np.linalg.norm(v)
    return np.degrees(np.arccos(np.clip(u @ v / norm, -1, 1))) if norm else np.nan


def features(p, score):
    """Measure valid joints only. Positive vertical offsets point up."""
    if p is None:
        return {}
    p = np.asarray(p, dtype=float)
    s, e, w, h = p.reshape(4, 2, 3)
    if min(s[:, 2]) < score:
        return {}
    center = s[:, :2].mean(0)
    out = {"sx": center[0], "sy": -center[1], "span": abs(s[0, 0] - s[1, 0])}
    if min(h[:, 2]) >= score:
        out["lean"] = center[0] - h[:, 0].mean()
    for name, q in [("e", e), ("w", w)]:
        good = q[q[:, 2] >= score]
        out[name + "n"] = len(good)
        if len(good):
            out[name + "x"] = good[:, 0].mean() - center[0]
            out[name + "y"] = center[1] - good[:, 1].mean()
        if len(good) == 2:
            out[name + "span"] = abs(q[0, 0] - q[1, 0])
    for key, pts in [("elbow", (s, e, w)), ("shoulder", (h, s, e))]:
        angles = []
        for a, b, c in zip(*pts):
            if min(a[2], b[2], c[2]) >= score:
                angles.append(angle(a[:2] - b[:2], c[:2] - b[:2]))
        if angles:
            out[key] = np.mean(angles)
    return out


def matrix(rows, model, score):
    """Create one series per measured feature, preserving missing frames."""
    data = [features(r[model], score) for r in rows]
    return {
        k: np.array([r.get(k, np.nan) for r in data])
        for k in sorted(set().union(*data))
    }
