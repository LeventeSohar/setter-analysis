"""Recompute both poses on identical contact crops, with full-frame coordinates."""

import argparse
import json
from pathlib import Path

from src.dataset.schema import Rect
from src.detect.pose import _overlap
from src.detect.yolo import YoloPose

from .geometry import orientation


def measure(cfg, case, model, landmarker, data):
    """Match YOLO against the reviewed box and collect an independent MediaPipe pose."""
    import cv2
    import mediapipe as mp

    rotation, rally, frame, track, note = case
    folder = data / "derived" / cfg["match"] / f"rally_{rally:04}"
    ds = json.loads((folder / "dataset.json").read_text())
    (box,) = [
        o["boundingBox"]
        for o in ds["observations"]
        if o["frameIndex"] == frame and o["trackId"] == track
    ]
    reviewed = cfg.get("reviewed_boxes", {}).get(str(rotation))
    if reviewed:
        box = reviewed
    img = cv2.imread(str(folder / "frames" / f"f{frame:04}.png"))
    if img is None:
        cap = cv2.VideoCapture(str(data / ds["clip"]["sourceFile"]))
        try:
            for _ in range(frame + 1):
                ok, img = cap.read()
                if not ok:
                    raise ValueError(f"Cannot decode frame {frame}")
        finally:
            cap.release()
        res = ds["clip"]["resolution"]
        img = cv2.resize(img, (res["width"], res["height"]))
    H, W = img.shape[:2]
    h = box["height"]
    cx = box["x"] + box["width"] / 2
    pad = h * cfg["padding"]
    half = h * cfg["crop_width_heights"] / 2
    half = int(half)
    cy = round(box["y"] + h / 2)
    d = round(h / 2 + pad)
    x, y = max(0, round(cx) - half), max(0, cy - d)
    crop = img[y : cy + d, x : round(cx) + half].copy()
    if str(rotation) in cfg["reviewed_crops"]:
        x, y, right, bottom = cfg["reviewed_crops"][str(rotation)]
        crop = img[y:bottom, x:right].copy()
    ch, cw = crop.shape[:2]
    target = Rect(box["x"] - x, box["y"] - y, box["width"], h)
    matches = [
        (_overlap(b, target), points)
        for b, _, points in model.poses(crop)
        if _overlap(b, target) >= cfg["min_iou"]
    ]
    yp = []
    if len(matches) == 1:
        yp = [[u + x, v + y, s] for u, v, s in matches[0][1]]
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    mp2, world = [], []
    for mirror in (False, True):
        im = cv2.flip(rgb, 1) if mirror else rgb
        pred = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=im))
        order = list(range(33))
        if mirror:
            order = [0, 4, 5, 6, 1, 2, 3, 8, 7] + [
                i + 1 if i % 2 else i - 1 for i in range(9, 33)
            ]
        options = []
        for pose, xyz in zip(pred.pose_landmarks, pred.pose_world_landmarks):
            pts = [
                [
                    (1 - pose[i].x if mirror else pose[i].x) * cw + x,
                    pose[i].y * ch + y,
                    pose[i].visibility,
                ]
                for i in order
            ]
            if pts[11][1] + pts[12][1] >= pts[23][1] + pts[24][1]:
                continue
            if not yp:
                continue
            gap = sum(
                abs(pts[i][k] - yp[j][k])
                for i, j in [(11, 5), (12, 6), (23, 11), (24, 12)]
                for k in (0, 1)
            ) / (4 * h)
            if gap <= cfg["max_disagreement"]:
                options.append(
                    (
                        gap,
                        pts,
                        [
                            [xyz[i].x * (-1 if mirror else 1), xyz[i].y, xyz[i].z]
                            for i in order
                        ],
                    )
                )
        if options:
            _, mp2, world = min(options, key=lambda o: o[0])
            break
    facing = orientation(ds["calibration"]["transform"], W, H, yp, mp2, world, h, cfg)
    ball = next(f["ballPosition"] for f in ds["frames"] if f["index"] == frame)
    return {
        "rotation": rotation,
        "clip": ds["clip"]["id"],
        "frame": frame,
        "track": track,
        "seconds": frame / ds["clip"]["frameRate"],
        "note": note,
        "ball": ball,
        "box": box,
        "manual_box": bool(reviewed),
        "crop": [x, y, cw, ch],
        "matches": len(matches),
        "yolo": yp,
        "mediapipe": mp2,
        "world": world,
        "mirrored_retry": mirror,
        "facing": facing,
    }, img


def main():
    """Run the reviewed cases from the repository root."""
    import mediapipe as mp

    from .render import render

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path(__file__).with_name("cases.json")
    )
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("pose-results"))
    parser.add_argument(
        "--replays",
        action="store_true",
        help="Export silent MP4 review clips with FFmpeg",
    )
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    args.out.mkdir(exist_ok=True, parents=True)
    model = YoloPose()
    vision = mp.tasks.vision
    opts = vision.PoseLandmarkerOptions(
        num_poses=cfg["mp_count"],
        min_pose_detection_confidence=cfg["mp_detection"],
        base_options=mp.tasks.BaseOptions(
            model_asset_path="pose_landmarker_heavy.task",
            delegate=mp.tasks.BaseOptions.Delegate.CPU,
        ),
    )
    with vision.PoseLandmarker.create_from_options(opts) as landmarker:
        results = [measure(cfg, c, model, landmarker, args.data) for c in cfg["cases"]]
    for r, _ in results:
        review = cfg.get("direction_reviews", {}).get(r["clip"])
        if review and review["contact"] == r["frame"]:
            r["direction_review"] = {"status": "proposed", **review}
    (args.out / "measurements.json").write_text(
        json.dumps([r for r, _ in results], indent=2, allow_nan=False)
    )
    for r, _ in results:
        print(r["rotation"], r["matches"], len(r["mediapipe"]), r["facing"])
    render(results, cfg, args.out)
    if args.replays:
        from .replay import replay

        replay(results, cfg, args.data, args.out)


if __name__ == "__main__":
    main()
