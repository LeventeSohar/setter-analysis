"""
Command-line entry for FR-6/7, and the component's composition root.

This is the only module in ``src/calibration`` that imports the config loader.
``main`` lives here rather than in ``__main__.py`` so the tests can call it with
an argv list instead of a subprocess (NFR-R1).

It takes the four bounding lines as image coordinates rather than reading FR-4's
output, because no CLI may import another stage (NFR-R6) and because this keeps
the stage runnable by hand against a frame measured in an image viewer. Wiring
FR-4's labelled lines into a ``CourtBoundary`` is the runner's job.

Exit codes follow FR-1 and FR-4: 0 when the calibration resolved, 2 when it ran
and could not, 1 when the input or the config would not load. A batch script has
to tell an unusable clip from a broken invocation.
"""

from __future__ import annotations

import argparse
import json
from typing import Any, Optional, Sequence

from src.calibration.calibration import (
    CalibrationError,
    CalibrationResult,
    CourtBoundary,
    CourtCalibration,
    CrossLineCheck,
)
from src.dataset.schema import Point

EXIT_RESOLVED = 0
EXIT_FAILED = 1
EXIT_UNRESOLVED = 2


def parse_segment(text: str) -> tuple[Point, Point]:
    """Parse ``x1,y1,x2,y2`` into two image points.

    Raises ``ValueError`` with the offending text, so argparse reports what the
    user typed rather than a bare conversion error.
    """
    parts = text.split(",")
    if len(parts) != 4:
        raise ValueError(f"a line needs four comma-separated numbers, got {text!r}")
    try:
        values = [float(part) for part in parts]
    except ValueError as error:
        raise ValueError(f"{text!r} is not four numbers: {error}") from error
    return (Point(x=values[0], y=values[1]), Point(x=values[2], y=values[3]))


def parse_check(text: str) -> CrossLineCheck:
    """Parse ``NAME:x1,y1,x2,y2:distance`` into a held-out line check."""
    parts = text.split(":")
    if len(parts) != 3:
        raise ValueError(
            f"a check is NAME:x1,y1,x2,y2:distance, got {text!r}"
        )
    name, segment, distance = parts
    try:
        along = float(distance)
    except ValueError as error:
        raise ValueError(f"{distance!r} is not a distance in metres") from error
    return CrossLineCheck(name=name, segment=parse_segment(segment), distance=along)


def describe(result: CalibrationResult) -> dict[str, Any]:
    """Return a small summary of a result, for CLI output and logging."""
    return {
        "isResolved": result.is_resolved,
        "confidence": result.confidence,
        "restsOnInference": result.rests_on_inference,
        "corners": (
            None
            if result.corners is None
            else [{"x": point.x, "y": point.y} for point in result.corners]
        ),
        "transform": result.transform,
        "checkErrors": dict(result.check_errors),
        "maxCheckError": result.max_check_error,
        "predictedLines": list(result.predicted_lines),
        "notes": list(result.notes),
    }


def build_parser() -> argparse.ArgumentParser:
    """Return the argument parser, kept separate so a test can inspect it."""
    parser = argparse.ArgumentParser(
        prog="python -m src.calibration",
        description="Compute the image-to-court transform from four court lines.",
    )
    parser.add_argument("--near-baseline", required=True, help="x1,y1,x2,y2 in pixels")
    parser.add_argument("--far-baseline", required=True, help="x1,y1,x2,y2 in pixels")
    parser.add_argument(
        "--sideline",
        required=True,
        action="append",
        help="x1,y1,x2,y2 in pixels; give this twice. Which is left is worked out",
    )
    parser.add_argument(
        "--check",
        action="append",
        default=[],
        help="NAME:x1,y1,x2,y2:distance — a cross line held out of the fit",
    )
    parser.add_argument(
        "--detection-confidence",
        type=float,
        default=1.0,
        help="FR-4's own confidence; zero means FR-4 refused, so nothing is calibrated (default 1.0)",
    )
    parser.add_argument(
        "--predicted",
        action="append",
        default=[],
        help="name of a boundary line FR-4 placed without seeing it",
    )
    parser.add_argument("--config", default=None, help="path to a config file")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Calibrate from the command line and print a summary.

    Returns 0 when the calibration resolved, 2 when it ran and could not, and 1
    when the config or the arguments would not load.
    """
    from src.config.loader import DEFAULT_CONFIG_PATH, ConfigError, load_config

    arguments = build_parser().parse_args(argv)

    # Counted before anything is built: with one --sideline, index 0 and index
    # -1 are the same line, so a boundary assembled first would hold two copies
    # of it and only fail later, somewhere less obvious.
    if len(arguments.sideline) != 2:
        print(f"error: --sideline is needed exactly twice, got {len(arguments.sideline)}")
        return EXIT_FAILED

    try:
        boundary = CourtBoundary(
            near_baseline=parse_segment(arguments.near_baseline),
            far_baseline=parse_segment(arguments.far_baseline),
            first_sideline=parse_segment(arguments.sideline[0]),
            second_sideline=parse_segment(arguments.sideline[1]),
        )
        checks = [parse_check(text) for text in arguments.check]
    except ValueError as error:
        print(f"error: {error}")
        return EXIT_FAILED

    path = DEFAULT_CONFIG_PATH if arguments.config is None else arguments.config
    try:
        config = load_config(path)
        stage = CourtCalibration(config)
    except (ConfigError, CalibrationError) as error:
        print(f"error: {error}")
        return EXIT_FAILED

    try:
        result = stage.calibrate(
            boundary,
            checks=checks,
            detection_confidence=arguments.detection_confidence,
            predicted_lines=arguments.predicted,
        )
    except CalibrationError as error:
        print(f"error: {error}")
        return EXIT_FAILED
    print(json.dumps(describe(result), indent=2))
    return EXIT_RESOLVED if result.is_resolved else EXIT_UNRESOLVED
