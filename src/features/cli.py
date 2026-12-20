"""
Command-line entry for FR-33, and the component's composition root.

The only module in ``src/features`` that imports the config loader. ``main``
lives here rather than in ``__main__.py`` so the tests can call it with an argv
list instead of a subprocess (NFR-R1).

The input is a dataset file carrying FR-30's ``setContact``, FR-10's SETTER
role, FR-32's ``observations[].keypoints`` and a calibration, as the corpus
runner writes it. Nothing is written back: the features are not in the schema.

Exit codes follow the other stages: 0 when either feature was measured, 2 when
the file was read and neither was, 1 when the file or the config would not load
or the dataset has no analysed team.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Optional, Sequence

from src.features.extractor import FeatureError, FeatureExtractor, FeatureResult

EXIT_RESOLVED = 0
EXIT_FAILED = 1
EXIT_UNRESOLVED = 2


def describe(result: FeatureResult) -> dict[str, Any]:
    """Return a summary of a run. camelCase keys, as the schema uses."""
    return {
        "isResolved": result.is_resolved,
        "setterTrack": result.setter_track,
        "netDistance": result.net_distance,
        "lateralPosition": result.lateral_position,
        "distanceFrames": result.distance_frames,
        "positionWindow": result.position_window,
        "shoulderAngle": result.shoulder_angle,
        "shoulderCos2": result.shoulder_cos2,
        "shoulderSin2": result.shoulder_sin2,
        "shoulderFrames": result.shoulder_frames,
        "shoulderConsistency": result.shoulder_consistency,
        "notes": list(result.notes),
    }


def build_parser() -> argparse.ArgumentParser:
    """Return the argument parser, kept separate so a test can inspect it."""
    parser = argparse.ArgumentParser(
        prog="python -m src.features",
        description="Measure the setter's net distance and shoulder orientation before the set.",
    )
    parser.add_argument("dataset", type=Path, help="dataset JSON file to read")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument(
        "--output", type=Path, default=None, help="also write the summary to this file"
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Measure the features in one dataset file, report by exit code."""
    from src.config.loader import DEFAULT_CONFIG_PATH, ConfigError, load_config
    from src.dataset.io import DatasetError, read_dataset

    arguments = build_parser().parse_args(argv)

    try:
        dataset = read_dataset(arguments.dataset)
    except (DatasetError, OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_FAILED

    path = DEFAULT_CONFIG_PATH if arguments.config is None else arguments.config
    try:
        result = FeatureExtractor(load_config(path)).extract(dataset)
    except (ConfigError, FeatureError) as error:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_FAILED

    summary = json.dumps(describe(result), indent=2)
    print(summary)
    if arguments.output is not None:
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(summary + "\n", encoding="utf-8")
    return EXIT_RESOLVED if result.is_resolved else EXIT_UNRESOLVED
