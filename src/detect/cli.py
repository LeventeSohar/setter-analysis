"""
Command-line entry for FR-2, and the component's composition root.

The only module in ``src/detect`` that imports the config loader and chooses the
YOLO seam. ``main`` lives here rather than in ``__main__.py`` so the tests can
call it with an argv list instead of a subprocess (NFR-R1).

The transform comes from a dataset file rather than from FR-6/7 directly,
because no CLI may import another stage (NFR-R6) — and because the dataset file
is how stages are meant to communicate. Write one with calibration filled in,
then point this at it.

Exit codes follow FR-1, FR-4 and FR-6/7: 0 when people were found on the court,
2 when the frames were read and nobody was, 1 when a file or the config would
not load. Footage with nobody on the court is a finding, not a crash.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Optional, Sequence

from src.detect.detector import DetectError, DetectionResult, PlayerDetector

EXIT_FOUND = 0
EXIT_FAILED = 1
EXIT_EMPTY = 2


def describe(result: DetectionResult) -> dict[str, Any]:
    """Return a summary of a detection run. camelCase keys, as the schema uses."""
    counts = result.counts_per_frame()
    return {
        "frameCount": result.frame_count,
        "peopleFound": result.people_found,
        "kept": len(result.detections),
        "continuations": len(result.continuations),
        "occluderRow": result.occluder_row,
        "rejected": {
            "offCourt": result.rejected_off_court,
            "tooShort": result.rejected_short,
            "unplaceable": result.rejected_unplaceable,
        },
        "perFrame": [counts[index] for index in sorted(counts)],
        "notes": list(result.notes),
    }


def build_parser() -> argparse.ArgumentParser:
    """Return the argument parser, kept separate so a test can inspect it."""
    parser = argparse.ArgumentParser(
        prog="python -m src.detect",
        description="Find the people standing on the court in still frames.",
    )
    parser.add_argument("frames", type=Path, nargs="+", help="stills from one clip")
    parser.add_argument(
        "--dataset",
        type=Path,
        required=True,
        help="a dataset file whose calibration holds the image-to-court transform",
    )
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument(
        "--weights",
        default=None,
        help="YOLO weight file; the seam's default is used when omitted",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Detect, report by exit code, and print a summary."""
    from src.config.loader import DEFAULT_CONFIG_PATH, ConfigError, load_config
    from src.dataset.io import DatasetError, read_dataset

    arguments = build_parser().parse_args(argv)

    try:
        dataset = read_dataset(arguments.dataset)
    except (DatasetError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_FAILED

    if dataset.calibration is None:
        print(
            f"error: {str(arguments.dataset)!r} has no calibration, so there is "
            f"no transform to place anyone with; run FR-6/7 first",
            file=sys.stderr,
        )
        return EXIT_FAILED

    path = DEFAULT_CONFIG_PATH if arguments.config is None else arguments.config
    try:
        config = load_config(path)
        stage = PlayerDetector(config)
    except (ConfigError, DetectError) as error:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_FAILED

    try:
        from src.detect.images import FrameError, load_frames
    except ModuleNotFoundError:
        print(
            "error: reading a frame needs OpenCV, which is not installed; "
            "install opencv-python",
            file=sys.stderr,
        )
        return EXIT_FAILED

    try:
        images = load_frames(arguments.frames)
    except FrameError as error:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_FAILED

    detector = None
    if arguments.weights is not None:
        from src.detect.yolo import YoloDetector

        detector = YoloDetector(
            weights=arguments.weights, confidence=stage.confidence_threshold
        )

    try:
        result = stage.detect(images, dataset.calibration.transform, detector=detector)
    except DetectError as error:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_FAILED

    print(json.dumps(describe(result), indent=2))
    return EXIT_FOUND if result.detections else EXIT_EMPTY
