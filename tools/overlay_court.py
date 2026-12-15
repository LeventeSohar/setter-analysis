"""
Draw the calibrated court back onto a frame, and look at it.

FR-4 reports which lines it found and FR-6/7 reports a confidence, and both
numbers were plausible on the day FR-4 labelled an advertising banner as the far
baseline. The only check that caught it was a picture. This is that check, made
repeatable: it runs the real stages, projects CourtModel's seven lines back
through the fitted homography, and draws them on the frame. If the drawn lines
sit on the paint, the calibration is right in the only sense that matters.

This is a tool, not a stage. It lives outside ``src/`` because it is the one
place allowed to import two stages at once — composing them is the runner's job
(FR-21), and until the runner exists this script is a stand-in for it. The
adapter below is the part that will move there.

Usage::

    python -m tools.overlay_court data/derived/<match>/rally_<NNNN>/stills/*.png --output overlay.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional, Sequence

from src.calibration.calibration import (
    CalibrationResult,
    CourtBoundary,
    CourtCalibration,
    CrossLineCheck,
)
from src.calibration.homography import fit_transform, project
from src.config.loader import DEFAULT_CONFIG_PATH, load_config
from src.court.detector import CourtDetection, CourtDetector
from src.courtmodel.model import CourtLine, CourtModel
from src.dataset.schema import Point

# Lines that bound the court, paired with the field of CourtBoundary they fill.
# CourtBoundary names its sidelines first and second rather than left and right
# because it works out which is which from the image; the names here are only
# what FR-4 called them.
BOUNDARY_LINES = {
    "near_baseline": CourtLine.NEAR_BASELINE,
    "far_baseline": CourtLine.FAR_BASELINE,
    "first_sideline": CourtLine.LEFT_SIDELINE,
    "second_sideline": CourtLine.RIGHT_SIDELINE,
}

# The cross lines held out of the fit, which are the only independent evidence
# that the four corners were the court's corners.
CHECK_LINES = (
    CourtLine.NEAR_ATTACK_LINE,
    CourtLine.CENTRE_LINE,
    CourtLine.FAR_ATTACK_LINE,
)

DETECTED_COLOUR = (0, 220, 255)      # amber: what FR-4 saw
PROJECTED_COLOUR = (0, 255, 0)       # green: where the calibration says it is
CORNER_COLOUR = (255, 80, 255)       # magenta: the four fitted corners


def boundary_from_detection(detection: CourtDetection) -> Optional[CourtBoundary]:
    """Map FR-4's labelled lines onto the four bounding lines FR-6/7 needs.

    ``None`` when any of the four is missing, because three corners do not
    determine a homography and a predicted line is not a detected one.
    """
    segments = {
        field: detection.line(line) for field, line in BOUNDARY_LINES.items()
    }
    if any(segment is None for segment in segments.values()):
        return None
    return CourtBoundary(
        **{
            field: (segment.start, segment.end)
            for field, segment in segments.items()
            if segment is not None
        }
    )


def checks_from_detection(
    detection: CourtDetection, court: CourtModel
) -> list[CrossLineCheck]:
    """Turn the cross lines FR-4 found into held-out checks for FR-6/7.

    Only lines that were actually seen are used. A line FR-4 placed from its
    camera model would agree with the fit by construction and so would check
    nothing — it would be the homography marking its own work.
    """
    checks = []
    for line in CHECK_LINES:
        segment = detection.line(line)
        if segment is None:
            continue
        checks.append(
            CrossLineCheck(
                name=line.value,
                segment=(segment.start, segment.end),
                distance=court.line_distance(line),
            )
        )
    return checks


def court_to_image_transform(
    result: CalibrationResult, court: CourtModel
) -> Optional[list[list[float]]]:
    """Return the inverse of the calibration, for drawing the court on a frame.

    Fitted from the same four corner correspondences with the pairs reversed
    rather than inverted numerically, so a drawing error cannot be blamed on a
    matrix inversion the stage never performs.
    """
    if result.corners is None or result.transform is None:
        return None
    width, length = court.width, court.length
    court_corners = (
        Point(x=0.0, y=0.0),
        Point(x=width, y=0.0),
        Point(x=width, y=length),
        Point(x=0.0, y=length),
    )
    return fit_transform(list(zip(court_corners, result.corners)))


def draw(frame, detection: CourtDetection, result: CalibrationResult, court: CourtModel):
    """Return a copy of the frame with the detected and projected lines on it."""
    import cv2

    canvas = frame.copy()

    for segment in detection.lines.values():
        cv2.line(
            canvas,
            (int(round(segment.start.x)), int(round(segment.start.y))),
            (int(round(segment.end.x)), int(round(segment.end.y))),
            DETECTED_COLOUR,
            4,
        )

    inverse = court_to_image_transform(result, court)
    if inverse is not None:
        for line in court.court_lines():
            start, end = court.line_endpoints(line)
            first = project(inverse, start)
            second = project(inverse, end)
            if first is None or second is None:
                continue
            cv2.line(
                canvas,
                (int(round(first.x)), int(round(first.y))),
                (int(round(second.x)), int(round(second.y))),
                PROJECTED_COLOUR,
                2,
            )
            cv2.putText(
                canvas,
                line.value,
                (int(round(first.x)) + 4, int(round(first.y)) - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                PROJECTED_COLOUR,
                1,
                cv2.LINE_AA,
            )

    if result.corners is not None:
        for corner in result.corners:
            cv2.circle(
                canvas, (int(round(corner.x)), int(round(corner.y))), 7, CORNER_COLOUR, 2
            )

    return canvas


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Detect, calibrate, draw, and report. 0 on success, 1 on failure."""
    from src.court.images import FrameError, load_frames

    parser = argparse.ArgumentParser(prog="python -m tools.overlay_court")
    parser.add_argument("frames", type=Path, nargs="+")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--output", type=Path, default=Path("overlay.png"))
    arguments = parser.parse_args(argv)

    try:
        images, size = load_frames(arguments.frames)
    except FrameError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    config = load_config(arguments.config)
    court = CourtModel()

    detection = CourtDetector(config, court=court).detect(images, size)
    print(f"FR-4: {len(detection.lines)}/7 lines, confidence {detection.confidence:.3f}")
    for line in sorted(detection.lines, key=lambda item: item.value):
        print(f"       {line.value}")
    missing = detection.missing(court)
    if missing:
        print(f"       missing: {', '.join(line.value for line in missing)}")

    boundary = boundary_from_detection(detection)
    if boundary is None:
        print("error: a bounding line is missing, so there is no homography to draw")
        return 1

    checks = checks_from_detection(detection, court)
    result = CourtCalibration(config, court=court).calibrate(
        boundary, checks=checks, detection_confidence=detection.confidence
    )

    print(
        f"FR-6/7: resolved {result.is_resolved}, confidence {result.confidence:.3f}"
    )
    for name, error in sorted(result.check_errors.items()):
        print(f"        {name} lands {error:.3f} m from where it should")
    for note in result.notes:
        print(f"        note: {note}")

    import cv2

    cv2.imwrite(str(arguments.output), draw(images[0], detection, result, court))
    print(f"wrote {arguments.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
