"""
Command-line entry for FR-30, and the component's composition root.

The only module in ``src/setcontact`` that imports the config loader. ``main``
lives here rather than in ``__main__.py`` so the tests can call it with an argv
list instead of a subprocess (NFR-R1).

The input is a dataset file carrying FR-29's ``serveContact``, FR-10's SETTER
role (``python -m src.setter --write``) and FR-3's ``frames[].ballPosition``
(``python -m src.detect --ball --write``). ``--write`` writes it back with
``setContact`` and ``setterTouched`` set (schema 0.4.0).

Exit codes follow the other stages: 0 when it decided (a contact, none by
the setter, or a setter named by the ball), 2 when the file was read and it could not decide, 1 when the file
or the config would not load or the dataset has no analysed team.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Optional, Sequence

from src.setcontact.detector import (
    SetContactDetector,
    SetContactError,
    SetContactResult,
    apply_set_contact,
)

EXIT_RESOLVED = 0
EXIT_FAILED = 1
EXIT_UNRESOLVED = 2


def describe(result: SetContactResult) -> dict[str, Any]:
    """Return a summary of a run. camelCase keys, as the schema uses."""
    return {
        "isResolved": result.is_resolved,
        "setContact": result.set_contact,
        "setterTouched": result.setter_touched,
        "setterTrack": result.setter_track,
        "otherFrame": result.other_frame,
        "otherTrack": result.other_track,
        "namedByBall": result.named_by_ball,
        "reversals": [
            {
                "frame": reversal.frame_index,
                "position": reversal.position.to_dict(),
                "fall": reversal.fall,
                "rise": reversal.rise,
                "across": reversal.across,
                "belowTop": reversal.below_top,
            }
            for reversal in result.reversals
        ],
        "notes": list(result.notes),
    }


def build_parser() -> argparse.ArgumentParser:
    """Return the argument parser, kept separate so a test can inspect it."""
    parser = argparse.ArgumentParser(
        prog="python -m src.setcontact",
        description="Find the setter's contact in one clip from the ball's path.",
    )
    parser.add_argument("dataset", type=Path, help="dataset JSON file to read")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument(
        "--output", type=Path, default=None, help="also write the summary to this file"
    )
    parser.add_argument(
        "--write",
        type=Path,
        default=None,
        help="write the dataset back with setContact and setterTouched set",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Find the setter's contact in one dataset file, report by exit code."""
    from src.config.loader import DEFAULT_CONFIG_PATH, ConfigError, load_config
    from src.dataset.io import DatasetError, read_dataset, write_dataset

    arguments = build_parser().parse_args(argv)

    try:
        dataset = read_dataset(arguments.dataset)
    except (DatasetError, OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_FAILED

    path = DEFAULT_CONFIG_PATH if arguments.config is None else arguments.config
    try:
        result = SetContactDetector(load_config(path)).detect(dataset)
    except (ConfigError, SetContactError) as error:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_FAILED

    summary = json.dumps(describe(result), indent=2)
    print(summary)
    if arguments.output is not None:
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(summary + "\n", encoding="utf-8")
    if arguments.write is not None:
        arguments.write.parent.mkdir(parents=True, exist_ok=True)
        write_dataset(apply_set_contact(dataset, result), arguments.write)
    return EXIT_RESOLVED if result.is_resolved else EXIT_UNRESOLVED
