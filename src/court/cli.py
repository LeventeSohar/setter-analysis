"""The command line for court detection (NFR-R1).

Takes still frames, not a clip. Composing ``RallyClip`` with ``CourtDetector``
is the runner's job (FR-21); doing it here would be an import between stages,
which NFR-R6 forbids. Extract stills into ``data/derived/<match>/rally_<NNNN>/stills/`` first.

``main`` lives here rather than in ``__main__.py`` so the tests can call it
with an argv list, and rather than in ``detector.py`` because this is the
composition root: the only module in this component that imports the config
loader and chooses the Hough detector.

Decoding the frames lives in ``src.court.images``, not here. This module used
to call ``cv2.imread`` directly, which put OpenCV in two modules of one
component against NFR-R2. The seam is imported inside ``main`` rather than at
the top, so importing ``src.court.cli`` still needs no OpenCV — the same
arrangement ``RallyClip.source`` uses for ``src/clip/source.py``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from src.config.loader import DEFAULT_CONFIG_PATH, ConfigError, load_config
from src.court.detector import CourtDetection, CourtDetector, CourtError
from src.courtmodel.model import CourtModel
EXIT_OK = 0
EXIT_ERROR = 1
EXIT_UNRESOLVED = 2


def describe(
    detection: CourtDetection, court: CourtModel, *, frame_count: int = 0
) -> dict[str, Any]:
    """Return a summary of a detection. camelCase keys, as the dataset file uses."""
    model = detection.model
    return {
        "frameCount": frame_count,
        "isResolved": detection.is_resolved,
        "confidence": round(detection.confidence, 3),
        "linesFound": len(detection.lines),
        "linesExpected": len(court.court_lines()),
        "lines": {
            line.value: {
                "start": {
                    "x": round(segment.start.x, 1),
                    "y": round(segment.start.y, 1),
                },
                "end": {"x": round(segment.end.x, 1), "y": round(segment.end.y, 1)},
                "lengthPixels": round(segment.length, 1),
                "angleDegrees": round(segment.angle_degrees, 1),
                "isCornerLine": court.is_corner_line(line),
                "frameSupport": round(detection.support.get(line, 0.0), 3),
            }
            for line, segment in sorted(
                detection.lines.items(), key=lambda item: item[0].value
            )
        },
        "cameraModel": None
        if model is None
        else {
            "a": round(model.a, 3),
            "b": round(model.b, 3),
            "c": round(model.c, 3),
            "maxResidualPixels": round(model.max_residual, 3),
        },
        "missing": [
            {
                "line": line.value,
                "predictedY": (
                    None
                    if detection.predicted_y(line, court) is None
                    else round(detection.predicted_y(line, court), 1)
                ),
            }
            for line in detection.missing(court)
        ],
        "rejectedSegments": len(detection.rejected),
        "notes": list(detection.notes),
    }


def main(argv: list[str] | None = None) -> int:
    """Detect court lines across frames of one clip and report by exit code.

    Exit 0 when all four corner lines were found, 1 when a frame or the config
    could not be read, and 2 when the frames were read but no court could be
    resolved from them. The third code exists because footage without a usable
    court is a finding, not a crash.
    """
    parser = argparse.ArgumentParser(
        prog="python -m src.court",
        description="Find and label the court lines across frames of one clip.",
    )
    parser.add_argument(
        "frames",
        type=Path,
        nargs="+",
        help="paths to still frames from one clip; more frames separate a line "
        "that is sometimes occluded from one that never is",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help=f"config file to read thresholds from (default: {DEFAULT_CONFIG_PATH})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="write the summary here as JSON instead of to stdout",
    )
    args = parser.parse_args(argv)

    try:
        config = load_config(args.config)
    except ConfigError as error:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_ERROR

    # Imported here, not at the top: src.court.images imports cv2 at module
    # level, so a top-level import would make `import src.court.cli` need
    # OpenCV and take the CLI's own tests with it (NFR-R8).
    try:
        from src.court.images import FrameError, load_frames
    except ModuleNotFoundError:
        print(
            "error: reading a frame needs OpenCV, which is not installed; "
            "install opencv-python",
            file=sys.stderr,
        )
        return EXIT_ERROR

    try:
        images, size = load_frames(args.frames)
    except FrameError as error:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_ERROR

    court = CourtModel()

    try:
        detector = CourtDetector(config, court=court)
        detection = detector.detect(images, size)
    except CourtError as error:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_ERROR

    summary = describe(detection, court, frame_count=len(images))
    text = json.dumps(summary, indent=2)
    if args.output is None:
        print(text)
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
        print(f"wrote {args.output}")

    if not detection.is_resolved:
        for note in detection.notes:
            print(f"warning: {note}", file=sys.stderr)
        return EXIT_UNRESOLVED
    return EXIT_OK