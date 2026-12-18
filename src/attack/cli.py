"""
Command-line entry for FR-31, and the component's composition root.

The only module in ``src/attack`` that imports the config loader. ``main``
lives here rather than in ``__main__.py`` so the tests can call it with an argv
list instead of a subprocess (NFR-R1).

The input is a dataset file carrying FR-30's ``setContact`` and
``setterTouched`` (``python -m src.setcontact --write``), FR-10's SETTER role
and FR-3's ``frames[].ballPosition``. ``--write`` writes it back with
``attackContact``, ``attackTrack`` and ``attackZone`` set (schema 0.5.0).

Exit codes follow the other stages: 0 when an attack was found, 2 when the
file was read and none was, 1 when the file or the config would not load or
the dataset has no analysed team.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Optional, Sequence

from src.attack.detector import AttackDetector, AttackError, AttackResult, apply_attack

EXIT_RESOLVED = 0
EXIT_FAILED = 1
EXIT_UNRESOLVED = 2


def describe(result: AttackResult) -> dict[str, Any]:
    """Return a summary of a run. camelCase keys, as the schema uses."""
    return {
        "isResolved": result.is_resolved,
        "attackContact": result.attack_contact,
        "attackTrack": result.attack_track,
        "attackZone": result.attack_zone,
        "apexFrame": result.apex_frame,
        "across": result.across,
        "belowTop": result.below_top,
        "shortOfNet": result.short_of_net,
        "notes": list(result.notes),
    }


def build_parser() -> argparse.ArgumentParser:
    """Return the argument parser, kept separate so a test can inspect it."""
    parser = argparse.ArgumentParser(
        prog="python -m src.attack",
        description="Find the attack after the set in one clip, and its zone.",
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
        help="write the dataset back with attackContact, attackTrack and attackZone set",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Find the attack in one dataset file, report by exit code."""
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
        result = AttackDetector(load_config(path)).detect(dataset)
    except (ConfigError, AttackError) as error:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_FAILED

    summary = json.dumps(describe(result), indent=2)
    print(summary)
    if arguments.output is not None:
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(summary + "\n", encoding="utf-8")
    if arguments.write is not None:
        arguments.write.parent.mkdir(parents=True, exist_ok=True)
        write_dataset(apply_attack(dataset, result), arguments.write)
    return EXIT_RESOLVED if result.is_resolved else EXIT_UNRESOLVED
