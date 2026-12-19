"""Check 2D features and missing-data behavior without footage."""

import pytest


@pytest.fixture
def pose():
    pytest.importorskip("numpy")
    return [
        [x, y, 1.0]
        for x, y in [
            (0, 0),
            (20, 0),
            (0, 10),
            (20, 10),
            (10, 10),
            (10, 10),
            (0, 50),
            (20, 50),
        ]
    ]


def test_angle_and_offsets(pose):
    from tools.motion.features import features

    f = features(pose, 0.5)
    assert (f["elbow"], f["wx"], f["wy"], f["span"]) == (90, 0, -10, 20)


def test_swap(pose):
    from tools.motion.features import features

    assert features(pose, 0.5) == features([pose[i ^ 1] for i in range(8)], 0.5)


def test_occlusion(pose):
    from tools.motion.features import features

    pose[4][2] = pose[5][2] = 0
    f = features(pose, 0.5)
    assert "elbow" not in f and "wy" not in f and f["span"] == 20


def test_disagreement(pose):
    import numpy as np

    from tools.motion.__main__ import combine

    other = [[x + 40, y, s] for x, y, s in pose]
    cfg = {"score": 0.5, "center_px": 12, "distance_px": 15, "angle_deg": 20}
    z = combine([{"yolo": pose, "mp": other}, {"yolo": pose, "mp": None}], cfg)[2]
    assert np.isnan(z["elbow"]).all()
