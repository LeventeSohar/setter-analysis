"""Measure both estimators in reviewed image regions, before the first contact frame."""

import json
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).parent


def frames():
    """Yield the 30 pre-contact frames in each reference rally."""
    centers = json.loads((HERE / "centres.json").read_text())
    for r in json.loads(Path("pose-results/measurements.json").read_text()):
        n = str(r["rotation"])
        cap = cv2.VideoCapture(
            "data/matches/" + r["clip"].replace("/", "/clips/") + ".mp4"
        )
        assert cap.get(cv2.CAP_PROP_FPS) == 30
        for i in range(r["frame"]):
            ok, img = cap.read()
            assert ok
            t = i - r["frame"]
            if t >= -30:
                center = int(np.interp(t, range(-30, 1, 3), centers[n]))
                yield n, t, center, img, r
        cap.release()


def extract(out):
    """Choose upright torsos closest to the reviewed setter axis and export raw joints."""
    import mediapipe as mp

    from src.detect.yolo import YoloPose

    model = YoloPose()
    vision = mp.tasks.vision
    opts = vision.PoseLandmarkerOptions(
        num_poses=4,
        min_pose_detection_confidence=0.15,
        base_options=mp.tasks.BaseOptions(
            model_asset_path="pose_landmarker_heavy.task",
            delegate=mp.tasks.BaseOptions.Delegate.CPU,
        ),
    )
    cfg = json.loads((HERE / "settings.json").read_text())
    out.mkdir(exist_ok=True, parents=True)
    heights = json.loads((HERE / "heights.json").read_text())
    records = []
    with vision.PoseLandmarker.create_from_options(opts) as lm:
        for n, t, x, img, r in frames():
            sy = int(np.interp(t, range(-30, 1, 3), heights[n]))
            a = x - cfg["radius"]
            b = sy - 130
            crop = img[b : sy + 205, a : x + cfg["radius"]].copy()
            h, w = crop.shape[:2]

            def rate(p, x=x, sy=sy):
                s = p[:2, :2].mean(0)
                hip = p[6:, :2].mean(0)
                if (
                    not cfg["torso_min"] < hip[1] - s[1] < cfg["torso_max"]
                    or not cfg["shoulder_min"] < s[1] < cfg["shoulder_max"]
                ):
                    return np.inf
                return np.hypot(s[0] - x, s[1] - sy)

            yp = [np.array(p[5:13]) + [a, b, 0] for _, _, p in model.poses(crop)]
            y = min(yp, key=rate, default=None)
            if y is not None and rate(y) > cfg["max_cost"]:
                y = None
            m = None
            for flip in [False, True]:
                rgb = cv2.cvtColor(
                    cv2.flip(crop, 1) if flip else crop, cv2.COLOR_BGR2RGB
                )
                pred = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
                pts = [
                    np.array(
                        [
                            [
                                a + w * ((1 - p[i].x) if flip else p[i].x),
                                b + h * p[i].y,
                                p[i].visibility,
                            ]
                            for i in (
                                [12, 11, 14, 13, 16, 15, 24, 23]
                                if flip
                                else [11, 12, 13, 14, 15, 16, 23, 24]
                            )
                        ]
                    )
                    for p in pred.pose_landmarks
                ]
                p = min(pts, key=rate, default=None)
                if p is not None and rate(p) <= cfg["max_cost"]:
                    m = p
                    break
            records.append(
                {
                    "rotation": int(n),
                    "clip": r["clip"],
                    "frame": r["frame"] + t,
                    "offset": t,
                    "yolo": None if y is None else y.tolist(),
                    "mp": None if m is None else m.tolist(),
                    "flip": flip,
                }
            )
            if t == -1:
                print(n, flush=True)
                (out / "joints.json").write_text(json.dumps(records))


if __name__ == "__main__":
    import sys

    extract(Path(sys.argv[1]))
