"""
Command-line entry for FR-29, and the component's composition root.

The only module in ``src/serve`` that imports the config loader. ``main`` lives
here rather than in ``__main__.py`` so the tests can call it with an argv list
instead of a subprocess (NFR-R1).

The input is a dataset file whose tracks carry FR-8's team, as
``tools/track_players.py --dataset`` writes one. ``--write`` writes it back with
``serveContact`` set, for FR-10.

Exit codes follow the other stages: 0 when serve contact was found, 2 when the
file was read and it could not be, 1 when the file or the config would not load
or the dataset has no analysed team.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Optional, Sequence

from src.serve.detector import ServeDetector, ServeError, ServeResult, apply_serve

EXIT_RESOLVED = 0
EXIT_FAILED = 1
EXIT_UNRESOLVED = 2


def describe(result: ServeResult) -> dict[str, Any]:
    """Return a summary of a detection. camelCase keys, as the schema uses."""
    return {
        "servingSide": None if result.serving_side is None else result.serving_side.value,
        "isResolved": result.is_resolved,
        "contactFrame": result.contact_frame,
        "serverTrack": result.server_track,
        "jumps": [
            {
                "trackId": jump.track_id,
                "first": jump.first,
                "last": jump.last,
                "contact": jump.contact,
                "peakRise": jump.peak_rise,
                "takeOff": jump.take_off.to_dict(),
            }
            for jump in result.jumps
        ],
        "confidence": result.confidence,
        "notes": list(result.notes),
    }


def build_parser() -> argparse.ArgumentParser:
    """Return the argument parser, kept separate so a test can inspect it."""
    parser = argparse.ArgumentParser(
        prog="python -m src.serve",
        description="Find serve contact in one clip from the server's jump.",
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
        help="write the dataset back with serveContact set",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Find serve contact in one dataset file, report by exit code, print a summary."""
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
        result = ServeDetector(load_config(path)).detect(dataset)
    except (ConfigError, ServeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_FAILED

    summary = json.dumps(describe(result), indent=2)
    print(summary)
    if arguments.output is not None:
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(summary + "\n", encoding="utf-8")
    if arguments.write is not None:
        arguments.write.parent.mkdir(parents=True, exist_ok=True)
        write_dataset(apply_serve(dataset, result), arguments.write)
    return EXIT_RESOLVED if result.is_resolved else EXIT_UNRESOLVED
