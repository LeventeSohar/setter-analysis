"""
Command-line entry for FR-5, and the component's composition root.

The only module in ``src/track`` that imports the config loader. ``main`` lives
here rather than in ``__main__.py`` so the tests can call it with an argv list
instead of a subprocess (NFR-R1).

The input is a detections file rather than a dataset file. Schema 0.3.0 made
``trackId`` nullable, so the dataset could hold an untracked observation, but
nothing writes one yet: FR-2's CLI has no ``--write`` (CONTEXT.md section 7;
this used to say ``trackId`` was required). The file is plain JSON, camelCase
like the schema, and ``tools/track_players.py`` writes one from FR-2's output::

    {
      "frames":     [{"index": 0, "timestamp": 0.0}, ...],
      "detections": [{"frameIndex": 0,
                      "box": {"x": .., "y": .., "width": .., "height": ..},
                      "courtPosition": {"x": .., "y": ..},
                      "appearance": [a, b]}, ...],
      "continuations": [ same shape as a detection ]
    }

``continuations`` are FR-2's boxes cut off by an occluding edge behind the far
baseline, which may only extend a track; a file without the key has none.

Every frame is listed, including the ones where nobody was found: an empty frame
is evidence about the tracks expected in it. ``appearance`` is the torso colour
``appearance.TorsoColour`` measured from the frame; this CLI opens no frames, so
the file has to carry it.

Exit codes follow the other stages: 0 when at least one track was confirmed, 2
when the file was read and none was, 1 when a file or the config would not load.
Exit 0 says some track survived, not that the tracks are trustworthy; the
confidence in the summary says that, and acting on it is the runner's job.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

from src.dataset.schema import Point, Rect
from src.track.tracker import PlayerTracker, TrackError, TrackingResult

EXIT_TRACKED = 0
EXIT_FAILED = 1
EXIT_EMPTY = 2


class DetectionsFileError(Exception):
    """Raised when a detections file is missing or does not hold detections."""


@dataclass(frozen=True)
class FileDetection:
    """One detection read from a file; satisfies the stage's ``DetectionLike``."""

    frame_index: int
    box: Rect
    court_position: Point
    appearance: tuple[float, ...]


def read_detections(path: Path) -> tuple[list[FileDetection], dict[int, float]]:
    """Return the detections and the frame timestamps held in a detections file."""
    try:
        data = json.loads(Path(path).read_text())
    except OSError as error:
        raise DetectionsFileError(f"{str(path)!r} could not be read: {error}") from error
    except json.JSONDecodeError as error:
        raise DetectionsFileError(f"{str(path)!r} is not JSON: {error}") from error

    try:
        timestamps = {int(frame["index"]): float(frame["timestamp"]) for frame in data["frames"]}
        detections = [
            FileDetection(
                frame_index=int(item["frameIndex"]),
                box=Rect.from_dict(item["box"]),
                court_position=Point.from_dict(item["courtPosition"]),
                appearance=tuple(float(value) for value in item["appearance"]),
            )
            for item in data["detections"]
        ]
    except (KeyError, TypeError, ValueError) as error:
        raise DetectionsFileError(
            f"{str(path)!r} is not a detections file: missing or malformed {error}"
        ) from error
    return detections, timestamps


def read_continuations(path: Path) -> list[FileDetection]:
    """Return the continuations held in a detections file; none when it has none.

    FR-2's boxes cut off by an occluding edge, stored under ``continuations``
    in the same record shape as a detection. A file written before they
    existed has no such key and is read as having none.
    """
    try:
        data = json.loads(Path(path).read_text())
    except OSError as error:
        raise DetectionsFileError(f"{str(path)!r} could not be read: {error}") from error
    except json.JSONDecodeError as error:
        raise DetectionsFileError(f"{str(path)!r} is not JSON: {error}") from error
    try:
        return [
            FileDetection(
                frame_index=int(item["frameIndex"]),
                box=Rect.from_dict(item["box"]),
                court_position=Point.from_dict(item["courtPosition"]),
                appearance=tuple(float(value) for value in item["appearance"]),
            )
            for item in data.get("continuations", [])
        ]
    except (KeyError, TypeError, ValueError) as error:
        raise DetectionsFileError(
            f"{str(path)!r} holds a malformed continuation: missing or malformed {error}"
        ) from error


def describe(result: TrackingResult) -> dict[str, Any]:
    """Return a summary of a tracking run. camelCase keys, as the schema uses."""
    return {
        "frameCount": result.frame_count,
        "detectionCount": result.detection_count,
        "continuationsUsed": result.continuations_used,
        "emptyFrames": result.empty_frames,
        "tracks": [
            {
                "trackId": track.track_id,
                "firstFrame": track.first_frame,
                "lastFrame": track.last_frame,
                "observations": len(track.observations),
                "referencePosition": _point(track.reference_position()),
            }
            for track in result.tracks
        ],
        "discardedTracks": result.discarded_tracks,
        "discardedObservations": result.discarded_observations,
        "closedStale": result.closed_stale,
        "colourRefusals": result.colour_refusals,
        "worstMargin": result.worst_margin,
        "worstMarginFrame": result.worst_margin_frame,
        "medianMargin": result.median_margin,
        "confidence": result.confidence,
        "notes": list(result.notes),
    }


def _point(point: Optional[Point]) -> Optional[dict[str, float]]:
    """Return a point as a rounded dictionary, for printing."""
    if point is None:
        return None
    return {"x": round(point.x, 2), "y": round(point.y, 2)}


def build_parser() -> argparse.ArgumentParser:
    """Return the argument parser, kept separate so a test can inspect it."""
    parser = argparse.ArgumentParser(
        prog="python -m src.track",
        description="Join per-frame player detections into tracks.",
    )
    parser.add_argument("detections", type=Path, help="a detections file")
    parser.add_argument("--config", type=Path, default=None)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Track, report by exit code, and print a summary."""
    from src.config.loader import DEFAULT_CONFIG_PATH, ConfigError, load_config

    arguments = build_parser().parse_args(argv)

    try:
        detections, timestamps = read_detections(arguments.detections)
        continuations = read_continuations(arguments.detections)
    except DetectionsFileError as error:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_FAILED

    path = DEFAULT_CONFIG_PATH if arguments.config is None else arguments.config
    try:
        stage = PlayerTracker(load_config(path))
        result = stage.track(detections, timestamps, continuations)
    except (ConfigError, TrackError) as error:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_FAILED

    print(json.dumps(describe(result), indent=2))
    return EXIT_TRACKED if result.tracks else EXIT_EMPTY
