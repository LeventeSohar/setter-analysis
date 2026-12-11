"""
Command-line entry for FR-8, and the component's composition root.

The only module in ``src/teams`` that imports the config loader. ``main`` lives
here rather than in ``__main__.py`` so the tests can call it with an argv list
instead of a subprocess (NFR-R1).

The input is a tracks file rather than a dataset file, because the dataset
schema has nowhere to put a torso colour (CONTEXT.md section 4). The file is
plain JSON, camelCase like the schema, and ``tools/track_players.py --tracks``
writes one from FR-5's output::

    {
      "tracks": [{"trackId": 1,
                  "observations": [{"frameIndex": 0,
                                    "courtPosition": {"x": .., "y": ..},
                                    "appearance": [a, b]}, ...]}, ...]
    }

Exit codes follow the other stages: 0 when both team colours were established,
2 when the file was read and they were not, 1 when a file or the config would
not load. Exit 0 says the teams were separated, not how well; the confidence in
the summary says that.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

from src.dataset.schema import Point
from src.teams.separator import TeamError, TeamResult, TeamSeparator

EXIT_SEPARATED = 0
EXIT_FAILED = 1
EXIT_UNRESOLVED = 2


class TracksFileError(Exception):
    """Raised when a tracks file is missing or does not hold tracks."""


@dataclass(frozen=True)
class FileObservation:
    """One observation read from a file; satisfies the stage's ``ObservationLike``."""

    frame_index: int
    court_position: Point
    appearance: tuple[float, ...]


@dataclass(frozen=True)
class FileTrack:
    """One track read from a file; satisfies the stage's ``TrackLike``."""

    track_id: int
    observations: tuple[FileObservation, ...]


def read_tracks(path: Path) -> list[FileTrack]:
    """Return the tracks held in a tracks file."""
    try:
        data = json.loads(Path(path).read_text())
    except OSError as error:
        raise TracksFileError(f"{str(path)!r} could not be read: {error}") from error
    except json.JSONDecodeError as error:
        raise TracksFileError(f"{str(path)!r} is not JSON: {error}") from error

    try:
        return [
            FileTrack(
                track_id=int(track["trackId"]),
                observations=tuple(
                    FileObservation(
                        frame_index=int(item["frameIndex"]),
                        court_position=Point.from_dict(item["courtPosition"]),
                        appearance=tuple(float(value) for value in item["appearance"]),
                    )
                    for item in track["observations"]
                ),
            )
            for track in data["tracks"]
        ]
    except (KeyError, TypeError, ValueError) as error:
        raise TracksFileError(
            f"{str(path)!r} is not a tracks file: missing or malformed {error}"
        ) from error


def describe(result: TeamResult) -> dict[str, Any]:
    """Return a summary of a separation run. camelCase keys, as the schema uses."""
    return {
        "resolved": result.is_resolved,
        "analysedSide": None if result.analysed_side is None else result.analysed_side.value,
        "nearColour": _colour(result.near_colour),
        "farColour": _colour(result.far_colour),
        "liberoColour": _colour(result.libero_colour),
        "tracks": [
            {
                "trackId": verdict.track_id,
                "observations": verdict.observation_count,
                "colour": _colour(verdict.colour),
                "side": None if verdict.side is None else verdict.side.value,
                "team": None if verdict.team is None else verdict.team.value,
                "isLibero": verdict.is_libero,
                "reason": verdict.reason.value,
            }
            for verdict in result.tracks
        ],
        "liberoTracks": list(result.libero_tracks()),
        "sideConflicts": list(result.side_conflicts()),
        "separation": result.separation,
        "coverage": result.coverage,
        "liberoClarity": result.libero_clarity,
        "confidence": result.confidence,
        "notes": list(result.notes),
    }


def _colour(colour: Optional[Sequence[float]]) -> Optional[list[float]]:
    """Return a colour as a rounded list, for printing."""
    if colour is None:
        return None
    return [round(value, 1) for value in colour]


def build_parser() -> argparse.ArgumentParser:
    """Return the argument parser, kept separate so a test can inspect it."""
    parser = argparse.ArgumentParser(
        prog="python -m src.teams",
        description="Say which team each track plays for, and find the libero.",
    )
    parser.add_argument("tracks", type=Path, help="a tracks file")
    parser.add_argument("--config", type=Path, default=None)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Separate the teams, report by exit code, and print a summary."""
    from src.config.loader import DEFAULT_CONFIG_PATH, ConfigError, load_config

    arguments = build_parser().parse_args(argv)

    try:
        tracks = read_tracks(arguments.tracks)
    except TracksFileError as error:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_FAILED

    path = DEFAULT_CONFIG_PATH if arguments.config is None else arguments.config
    try:
        stage = TeamSeparator(load_config(path))
        result = stage.separate(tracks)
    except (ConfigError, TeamError) as error:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_FAILED

    print(json.dumps(describe(result), indent=2))
    return EXIT_SEPARATED if result.is_resolved else EXIT_UNRESOLVED
