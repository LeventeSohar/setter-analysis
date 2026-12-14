"""
Command-line entry for FR-9, and the component's composition root.

The only module in ``src/rotation`` that imports the config loader. ``main``
lives here rather than in ``__main__.py`` so the tests can call it with an argv
list instead of a subprocess (NFR-R1).

The input is a dataset file whose analysed team is marked and whose players
carry a team: ``tools/track_players.py --dataset`` writes one from FR-5 and
FR-8's output.

``--write`` writes the dataset back with the slots in ``players[].slot`` for
FR-10 to read, the disputed tracks given no slot and role UNKNOWN.

Exit codes follow the other stages: 0 when the slots were assigned, 2 when the
file was read and they could not be, 1 when the file or the config would not
load or the dataset has no analysed team.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Optional, Sequence

from src.courtmodel.model import FRONT_ROW_SLOTS
from src.rotation.classifier import (
    RotationClassifier,
    RotationError,
    RotationResult,
    apply_slots,
)

EXIT_RESOLVED = 0
EXIT_FAILED = 1
EXIT_UNRESOLVED = 2


def describe(result: RotationResult) -> dict[str, Any]:
    """Return a summary of a classification. camelCase keys, as the schema uses."""
    return {
        "side": None if result.side is None else result.side.value,
        "isResolved": result.is_resolved,
        "window": None if result.window is None else list(result.window),
        "slots": [
            {
                "slot": result.slots[track_id],
                "trackId": track_id,
                "row": "front" if result.slots[track_id] in FRONT_ROW_SLOTS else "back",
            }
            for track_id in result.assigned_tracks()
        ],
        "score": result.score,
        "runnerUp": {str(track_id): slot for track_id, slot in sorted(result.runner_up.items())},
        "runnerUpScore": result.runner_up_score,
        "disputedSlots": list(result.disputed_slots()),
        "confidence": result.confidence,
        "notes": list(result.notes),
    }


def build_parser() -> argparse.ArgumentParser:
    """Return the argument parser, kept separate so a test can inspect it."""
    parser = argparse.ArgumentParser(
        prog="python -m src.rotation",
        description="Assign rotation slots to the analysed side of one clip.",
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
        help="write the dataset back with the slots filled in, for FR-10",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Classify one dataset file, report by exit code, and print a summary."""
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
        result = RotationClassifier(load_config(path)).classify(dataset)
    except (ConfigError, RotationError) as error:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_FAILED

    summary = json.dumps(describe(result), indent=2)
    print(summary)
    if arguments.output is not None:
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(summary + "\n", encoding="utf-8")
    if arguments.write is not None:
        arguments.write.parent.mkdir(parents=True, exist_ok=True)
        write_dataset(apply_slots(dataset, result), arguments.write)
    return EXIT_RESOLVED if result.is_resolved else EXIT_UNRESOLVED
