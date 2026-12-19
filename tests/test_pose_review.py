"""Synthetic court and occlusion cases without video or model downloads."""

import pytest


@pytest.fixture
def scene():
    np = pytest.importorskip("numpy")
    pitch = 0.2
    a, b = np.cos(pitch), np.sin(pitch)
    basis = np.array([[1, 0, 0], [0, -b, a], [0, -a, -b]])
    k = np.array([[5500, 0, 640], [0, 5500, 360], [0, 0, 1]])
    h = np.linalg.inv(k @ np.column_stack([basis[0], basis[1], [1, 5, 40]]))
    return np, basis, h


def test_axes(scene):
    from tools.pose_review.geometry import axes

    np, basis, h = scene
    actual, f = axes(h, 1280, 720, 0.04)
    assert f == pytest.approx(5500)
    assert np.allclose(actual, basis)


@pytest.mark.parametrize("angle", [0, 90, -90, 45])
def test_yaw(scene, angle):
    from tools.pose_review.geometry import orientation

    np, basis, h = scene
    p = [[0, 0, 1]] * 33
    world = np.zeros((33, 3))
    v = np.radians(angle)
    left = np.array([-np.cos(v), np.sin(v), 0])
    world[[11, 12, 23, 24]] = (
        np.array([left + [0, 0, 1], -left + [0, 0, 1], left, -left]) @ basis
    )
    cfg = {
        "max_axis_cosine": 0.04,
        "min_score": 0.5,
        "max_disagreement": 0.16,
        "min_horizontal": 0.45,
    }
    assert orientation(h, 1280, 720, p, p, world, 250, cfg)["yaw_deg"] == angle


def test_ambiguous():
    from tools.pose_review.geometry import orientation

    assert orientation(None, 0, 0, [], [], [], 0, {})["yaw_deg"] is None


def test_low_visibility():
    from tools.pose_review.geometry import orientation

    p = [[0, 0, 0.2]] * 33
    assert orientation(None, 0, 0, p, p, [], 250, {"min_score": 0.5})["yaw_deg"] is None
