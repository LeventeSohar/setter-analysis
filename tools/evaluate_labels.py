"""
Score FR-32's keypoints and FR-30's contact against the developer's hand labels.

Reads the labels written by the page ``tools/labelling.py`` builds:
``corpus/keypoint_labels.csv`` (eight joints on 60 setter frames, each visible
with its full-frame pixel position or hidden) and ``corpus/contact_labels.csv``
(the first ball-hand contact frame on 26 reviewed sets, empty for "can't
tell"). Labelled 2026-12-19 by the developer: 57 of the 60 frames (k45, k46
and k48 left unlabelled, k50 without its right hip), all 26 clips. The rules below were fixed
before any score was computed (CONTEXT.md section 6); the two marked
"fixed after the labels" were added after seeing which joints were hidden but
before looking at any comparison with FR-32.

Keypoints
---------
FR-32's keypoints for a frame are those on FR-10's setter's observation at that
frame in ``data/derived/<clip>/dataset.json`` (17 COCO points, analysis-size
pixels, as the labels). For every joint the developer marked visible:

- **Detected** when FR-32's point scores at least ``MIN_CONFIDENCE``, the
  pipeline's own gate (``features.min_keypoint_confidence``).
- **Pixel error**: the distance from the label to FR-32's point, whatever its
  confidence.
- **Correct** when that distance is within ``PCK_FRACTION`` of the frame's
  torso length, and FR-32's point is detected. The torso length is the
  distance from the labelled shoulder midpoint to the labelled hip midpoint
  when all four are visible; otherwise (fixed after the labels) the labelled
  same-side shoulder-to-hip distance that is visible (only one can be, since
  both would make all four visible); a frame with neither gets pixel errors
  but no correctness. A joint with no row for its frame counts as hidden for
  the torso, and is in neither the visible nor the hidden counts.
- **Swap-tolerant** (fixed after the labels): correct also when FR-32's point
  for the other side's same joint is within the tolerance and detected, since
  the pose model's left and right are unreliable on a setter seen from behind
  (CONTEXT.md section 7).

Visible joints are reported overall, per joint, per kind (at contact, 0.5 s
before) and per match. For every joint marked hidden, how often FR-32 places
it detected anyway, overall and per joint.

Contact
-------
For each clip with a marked frame, FR-30's frame (``corpus_run.csv``) and the
review's frame (``corpus/reviewed_features.csv``) as frames from the mark:
the share within each of ``TOLERANCES``, the median absolute error, the
errors themselves. "Can't tell" clips are counted and left out. Every marked
clip must have both frames, as the page offers only reviewed sets FR-30
found; one without is refused.

A ``visible`` cell other than 0 or 1, a missing column or a malformed dataset
is refused, naming its file.

    python -m tools.evaluate_labels [--output summary.json]
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
DERIVED = ROOT / "data" / "derived"
KEYPOINT_LABELS = ROOT / "corpus" / "keypoint_labels.csv"
CONTACT_LABELS = ROOT / "corpus" / "contact_labels.csv"
REVIEWED = ROOT / "corpus" / "reviewed_features.csv"
RUN = DERIVED / "corpus_run.csv"

PCK_FRACTION = 0.2
MIN_CONFIDENCE = 0.5
TOLERANCES = (0, 1, 2, 3, 5)
COCO = (
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
)


class LabelError(Exception):
    """A label or pipeline file is missing or malformed; the message names it."""


def other_side(joint: str) -> str:
    """Return the same joint on the other side: left_x <-> right_x."""
    side, part = joint.split("_", 1)
    return ("right_" if side == "left" else "left_") + part


def torso_length(labels: dict[str, Optional[tuple[float, float]]]) -> Optional[float]:
    """Return a frame's torso length from its labels, or None (see the module docstring)."""
    ls, rs = labels.get("left_shoulder"), labels.get("right_shoulder")
    lh, rh = labels.get("left_hip"), labels.get("right_hip")
    if ls and rs and lh and rh:
        shoulders = ((ls[0] + rs[0]) / 2, (ls[1] + rs[1]) / 2)
        hips = ((lh[0] + rh[0]) / 2, (lh[1] + rh[1]) / 2)
        return math.dist(shoulders, hips)
    sides = [math.dist(s, h) for s, h in ((ls, lh), (rs, rh)) if s and h]
    return sides[0] if sides else None


def score_keypoints(
    labels: Sequence[dict[str, str]], predicted: dict[tuple[str, int], list[dict[str, float]]]
) -> dict[str, Any]:
    """Return the keypoint summary for the labelled frames."""
    frames: dict[tuple[str, int], dict[str, Any]] = {}
    for row in labels:
        if row["visible"] not in ("0", "1"):
            raise LabelError(
                f"{KEYPOINT_LABELS}: {row['item']} {row['joint']} has visible {row['visible']!r}, not 0 or 1"
            )
        key = (row["clip_id"], int(row["frame"]))
        frame = frames.setdefault(key, {"kind": row["kind"], "joints": {}})
        frame["joints"][row["joint"]] = (
            (float(row["x"]), float(row["y"])) if row["visible"] == "1" else None
        )
    groups: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    hidden: dict[str, list[bool]] = defaultdict(list)
    no_torso = 0
    for (clip, index), frame in sorted(frames.items()):
        points = predicted.get((clip, index))
        if points is None:
            raise LabelError(f"no FR-32 keypoints on the setter in {clip} at frame {index}")
        torso = torso_length(frame["joints"])
        no_torso += torso is None
        for joint, label in frame["joints"].items():
            names = ("all", f"joint:{joint}", f"kind:{frame['kind']}", f"match:{clip.split('/')[0]}")
            mine = points[COCO.index(joint)]
            detected = mine["confidence"] >= MIN_CONFIDENCE
            if label is None:
                hidden["all"].append(detected)
                hidden[f"joint:{joint}"].append(detected)
                continue
            error = math.dist(label, (mine["x"], mine["y"]))
            swapped = points[COCO.index(other_side(joint))]
            swap_error = math.dist(label, (swapped["x"], swapped["y"]))
            for name in names:
                group = groups[name]
                group["detected"].append(detected)
                group["error"].append(error)
                if torso is not None:
                    group["correct"].append(detected and error <= PCK_FRACTION * torso)
                    group["swap_correct"].append(
                        (detected and error <= PCK_FRACTION * torso)
                        or (swapped["confidence"] >= MIN_CONFIDENCE and swap_error <= PCK_FRACTION * torso)
                    )
    def share(values: list[bool]) -> Optional[float]:
        return sum(values) / len(values) if values else None
    return {
        "frames": len(frames),
        "framesWithoutTorso": no_torso,
        "visibleJoints": {
            name: {
                "n": len(g["error"]),
                "detected": share(g["detected"]),
                "medianPixelError": statistics.median(g["error"]) if g["error"] else None,
                "pck": share(g["correct"]),
                "pckSwapTolerant": share(g["swap_correct"]),
                "nScored": len(g["correct"]),
            }
            for name, g in sorted(groups.items())
        },
        "hiddenJointsDetected": {name: {"n": len(v), "share": share(v)} for name, v in sorted(hidden.items())},
    }


def score_contacts(
    labels: Sequence[dict[str, str]], run: dict[str, dict[str, str]], reviewed: dict[str, dict[str, str]]
) -> dict[str, Any]:
    """Return FR-30's and the review's frames scored against the developer's marks."""
    cant_tell = sum(1 for r in labels if r["contact_frame"] == "")
    out: dict[str, Any] = {"clips": len(labels), "cantTell": cant_tell}
    for name, frame_of in (
        ("fr30", lambda c: run.get(c, {}).get("set_contact", "")),
        ("reviewed", lambda c: reviewed.get(c, {}).get("contact_frame", "")),
    ):
        errors = []
        for row in labels:
            if row["contact_frame"] == "":
                continue
            other = frame_of(row["clip_id"])
            if other == "":
                raise LabelError(f"no {name} contact frame for {row['clip_id']}")
            errors.append(int(other) - int(row["contact_frame"]))
        out[name] = {
            "within": {str(t): sum(abs(e) <= t for e in errors) for t in TOLERANCES},
            "of": len(errors),
            "medianAbsoluteError": statistics.median(abs(e) for e in errors) if errors else None,
            "errors": sorted(errors),
        }
    return out


def setter_keypoints(clips: Sequence[str]) -> dict[tuple[str, int], list[dict[str, float]]]:
    """Return FR-32's keypoints on FR-10's setter, per (clip, frame), from the datasets."""
    found = {}
    for clip in clips:
        path = DERIVED / clip / "dataset.json"
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError) as error:
            raise LabelError(f"{path} cannot be read: {error}") from error
        try:
            setters = [p["trackId"] for p in data["players"] if p.get("role") == "SETTER"]
            if len(setters) != 1:
                raise LabelError(f"{path} has {len(setters)} SETTER tracks, not one")
            for o in data["observations"]:
                if o["trackId"] == setters[0] and o.get("keypoints"):
                    found[(clip, o["frameIndex"])] = o["keypoints"]
        except KeyError as error:
            raise LabelError(f"{path} is malformed: missing {error}") from error
        except TypeError as error:
            raise LabelError(f"{path} is malformed: {error}") from error
    return found


def _read(path: Path, columns: Sequence[str] = ()) -> list[dict[str, str]]:
    """Return a CSV's rows, raising ``LabelError`` naming it when unreadable or short of a column."""
    try:
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            missing = [c for c in columns if c not in (reader.fieldnames or [])]
            if missing:
                raise LabelError(f"{path} lacks the column(s) {', '.join(missing)}")
            return list(reader)
    except OSError as error:
        raise LabelError(f"{path} cannot be read: {error}") from error


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Print the evaluation; 0 when evaluated, 1 when an input is unusable."""
    parser = argparse.ArgumentParser(prog="python -m tools.evaluate_labels")
    parser.add_argument("--output", type=Path, default=None)
    arguments = parser.parse_args(argv)
    try:
        keypoints = _read(
            KEYPOINT_LABELS, ("item", "clip_id", "frame", "kind", "joint", "visible", "x", "y")
        )
        contacts = _read(CONTACT_LABELS, ("item", "clip_id", "contact_frame"))
        predicted = setter_keypoints(sorted({r["clip_id"] for r in keypoints}))
        summary = {
            "keypoints": score_keypoints(keypoints, predicted),
            "contact": score_contacts(
                contacts,
                {r["clip_id"]: r for r in _read(RUN, ("clip_id", "set_contact"))},
                {r["clip_id"]: r for r in _read(REVIEWED, ("clip_id", "contact_frame"))},
            ),
        }
    except (LabelError, KeyError, ValueError) as error:
        print(f"error: {error!r}" if not isinstance(error, LabelError) else f"error: {error}", file=sys.stderr)
        return 1
    text = json.dumps(summary, indent=2)
    print(text)
    if arguments.output is not None:
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
