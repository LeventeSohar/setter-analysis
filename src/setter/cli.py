"""
Command-line entry for FR-10, and the component's composition root.

The only module in ``src/setter`` that imports the config loader. ``main`` lives
here rather than in ``__main__.py`` so the tests can call it with an argv list
instead of a subprocess (NFR-R1).

The input is a dataset file whose analysed players carry FR-9's slots:
``python -m src.rotation dataset.json --write slotted.json`` writes one.
``--write`` writes it back with the roles in ``players[].role``, after which
``Dataset.rotation()`` answers.

Exit codes follow the other stages: 0 when the setter was named, 2 when the file
was read and it could not be, 1 when the file or the config would not load or
the dataset has no analysed team.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Optional, Sequence

from src.setter.identifier import SetterError, SetterIdentifier, SetterResult, apply_roles

EXIT_RESOLVED = 0
EXIT_FAILED = 1
EXIT_UNRESOLVED = 2


def describe(result: SetterResult) -> dict[str, Any]:
    """Return a summary of an identification. camelCase keys, as the schema uses."""
    return {
        "side": None if result.side is None else result.side.value,
        "isResolved": result.is_resolved,
        "setterTrack": result.setter_track,
        "setterSlot": result.setter_slot,
        "rotation": result.rotation,
        "route": None if result.route is None else result.route.value,
        "window": None if result.window is None else list(result.window),
        "candidates": [
            {
                "slot": candidate.slot,
                "trackIds": list(candidate.track_ids),
                "isDisputed": candidate.is_disputed,
                "start": candidate.start,
                "fall": candidate.fall,
            }
            for candidate in result.candidates
        ],
        "roles": {str(track_id): role.value for track_id, role in sorted(result.roles.items())},
        "confidence": result.confidence,
        "notes": list(result.notes),
    }


def build_parser() -> argparse.ArgumentParser:
    """Return the argument parser, kept separate so a test can inspect it."""
    parser = argparse.ArgumentParser(
        prog="python -m src.setter",
        description="Name the setter and the roles of the analysed side of one clip.",
    )
    parser.add_argument("dataset", type=Path, help="dataset JSON file with slots to read")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument(
        "--output", type=Path, default=None, help="also write the summary to this file"
    )
    parser.add_argument(
        "--write",
        type=Path,
        default=None,
        help="write the dataset back with the roles filled in",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Identify the setter in one dataset file, report by exit code, print a summary."""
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
        result = SetterIdentifier(load_config(path)).identify(dataset)
    except (ConfigError, SetterError) as error:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_FAILED

    summary = json.dumps(describe(result), indent=2)
    print(summary)
    if arguments.output is not None:
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(summary + "\n", encoding="utf-8")
    if arguments.write is not None:
        arguments.write.parent.mkdir(parents=True, exist_ok=True)
        write_dataset(apply_roles(dataset, result), arguments.write)
    return EXIT_RESOLVED if result.is_resolved else EXIT_UNRESOLVED
