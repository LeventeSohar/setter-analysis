"""Court axes are +X right, +Y toward the net, +Z up."""

import numpy as np


def axes(transform, w, h, tolerance):
    """Recover court basis in camera space assuming centred principal point and square pixels."""
    a, b, _ = np.linalg.inv(transform).T
    a, b = [v - v[2] * np.array([w / 2, h / 2, 0]) for v in (a, b)]
    with np.errstate(divide="ignore", invalid="ignore"):
        f2 = (b[:2] @ b[:2] - a[:2] @ a[:2]) / (a[2] ** 2 - b[2] ** 2)
    if not np.isfinite(f2) or f2 <= 0:
        raise ValueError("degenerate calibration")
    f = np.sqrt(f2)
    x, y = [v / [f, f, 1] for v in (a, b)]
    if abs(x @ y) / (np.linalg.norm(x) * np.linalg.norm(y)) > tolerance:
        raise ValueError("nonorthogonal camera axes")
    x /= np.linalg.norm(x)
    z = np.cross(x, y)
    z /= np.linalg.norm(z)
    if x[0] < 0 or z[1] > 0:
        raise ValueError("unexpected camera side")
    return np.array([x, np.cross(z, x), z]), f


def orientation(transform, w, h, yp, mp, world, height, cfg):
    """Estimate chest normal, withholding yaw on unreliable or ambiguous inputs."""
    result = {"yaw_deg": None}
    if not yp or not mp:
        return dict(result, reason="missing or ambiguous pose")
    j = [11, 12, 23, 24]
    a, b = np.array(yp)[[5, 6, 11, 12]], np.array(mp)[j]
    gap = np.linalg.norm(a[:, :2] - b[:, :2], axis=1).mean() / height
    result.update(
        torso_gap=float(gap), torso_min=float(min(a[:, 2].min(), b[:, 2].min()))
    )
    if result["torso_min"] < cfg["min_score"] or gap > cfg["max_disagreement"]:
        return dict(result, reason="weak or conflicting torso landmarks")
    try:
        basis, f = axes(transform, w, h, cfg["max_axis_cosine"])
    except ValueError as err:
        return dict(result, reason=str(err))
    left, right, lh, rh = np.array(world)[j]
    n = basis @ np.cross(left - right + lh - rh, left + right - lh - rh)
    if not np.isfinite(n).all() or np.linalg.norm(n) == 0:
        return dict(result, reason="degenerate torso")
    n /= np.linalg.norm(n)
    if np.linalg.norm(n[:2]) < cfg["min_horizontal"]:
        return dict(result, reason="near vertical normal")
    return dict(
        result,
        normal=n.tolist(),
        focal_px=f.tolist(),
        yaw_deg=round(float(np.degrees(np.arctan2(n[0], n[1]))), 1),
        reason="experimental, possible left/right reversal",
    )
