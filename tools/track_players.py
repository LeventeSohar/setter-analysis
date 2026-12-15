"""
Run FR-2 on consecutive frames, write a detections file for FR-5, and draw it.

FR-5's CLI reads a detections file because no CLI may import another stage
(NFR-R6) and the dataset schema cannot yet hold an untracked observation. This
is the tool that writes one: it calibrates from stills with FR-4 and FR-6/7,
detects players on consecutive frames with FR-2, and writes what FR-5 needs.

With ``--tracks`` it also runs FR-5 and writes a tracks file for FR-8, whose CLI
cannot import FR-5 either. With ``--dataset`` it runs FR-5 and FR-8 and writes a
schema 0.2.0 dataset file for FR-9: the calibration, every frame, every tracked
observation, one player per track with FR-8's team (and role LIBERO for the
libero's tracks), and the two teams with the near side analysed. The detected
court lines are not copied in; the calibration's transform and confidence are. With ``--overlay`` it runs FR-5 and draws every
track's id and trail onto a grid of frames. Like ``overlay_court.py`` this exists because a plausible number
is not a check: a track that swaps players mid-clip reports the same counts as
one that does not, and only the picture shows which.

This is a tool, not a stage: ``tools/`` is the one place allowed to import two
stages at once, standing in for the runner (FR-21).

Usage::

    python -m tools.track_players data/derived/usa-bra-vnl2026/rally_0001/frames/f0*.png \\
        --calibration-frames data/derived/usa-bra-vnl2026/rally_0001/stills/f*.png \\
        --output detections.json --tracks tracks.json --dataset dataset.json \\
        --overlay tracks.png
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

from src.config.loader import DEFAULT_CONFIG_PATH, load_config
from src.courtmodel.model import CourtModel
from tools.overlay_court import boundary_from_detection, checks_from_detection

# One colour per track id, cycled. BGR, as OpenCV draws.
TRACK_COLOURS = (
    (0, 0, 255), (0, 200, 0), (255, 80, 0), (0, 220, 255), (255, 0, 255),
    (255, 255, 0), (0, 128, 255), (128, 0, 255), (255, 128, 128), (128, 255, 128),
    (40, 40, 160), (160, 160, 40),
)
TILES_ACROSS = 3
TILE_SCALE = 0.5


def calibrate(paths: Sequence[Path], config, court: CourtModel):
    """Return FR-6/7's result from stills, or None when there is no boundary."""
    from src.calibration.calibration import CourtCalibration
    from src.court.detector import CourtDetector
    from src.court.images import load_frames

    images, size = load_frames(paths)
    detection = CourtDetector(config, court=court).detect(images, size)
    boundary = boundary_from_detection(detection)
    if boundary is None:
        print("error: a bounding line is missing, so there is no homography")
        return None
    result = CourtCalibration(config, court=court).calibrate(
        boundary,
        checks=checks_from_detection(detection, court),
        detection_confidence=detection.confidence,
    )
    print(f"FR-6/7: resolved {result.is_resolved}, confidence {result.confidence:.3f}")
    return result if result.is_resolved else None


def detect(paths: Sequence[Path], first_index: int, transform, config, batch: int) -> list[dict]:
    """Run FR-2 over the frames in batches, so a long clip does not sit in memory,
    and measure each detection's torso colour from the frame it was found in.

    Returns the detections file's records and its continuations, FR-2's boxes cut
    off by an occluding edge. The colour is measured here because
    this is where the frames are already loaded; FR-5's CLI opens no frames.
    """
    from src.detect.detector import PlayerDetector
    from src.detect.images import load_frames
    from src.detect.yolo import YoloDetector
    from src.track.appearance import TorsoColour

    stage = PlayerDetector(config)
    engine = YoloDetector(confidence=stage.confidence_threshold)
    colour = TorsoColour(config)
    records = []
    cut = []
    for start in range(0, len(paths), batch):
        chunk = paths[start:start + batch]
        images = load_frames(chunk)
        result = stage.detect(
            images,
            transform,
            detector=engine,
            frame_indices=[first_index + start + offset for offset in range(len(chunk))],
        )
        for kind, found in (("detection", result.detections), ("continuation", result.continuations)):
            for d in found:
                image = images[d.frame_index - first_index - start]
                (records if kind == "detection" else cut).append({
                    "frameIndex": d.frame_index,
                    "box": d.box.to_dict(),
                    "courtPosition": d.court_position.to_dict(),
                    "confidence": d.confidence,
                    "appearance": list(colour.measure(image, d.box)),
                })
    return records, cut


def write_tracks(result, output: Path) -> None:
    """Write FR-5's tracks as the tracks file FR-8's CLI reads."""
    tracks = [
        {
            "trackId": track.track_id,
            "observations": [
                {
                    "frameIndex": observation.frame_index,
                    "courtPosition": observation.court_position.to_dict(),
                    "appearance": list(observation.appearance),
                }
                for observation in track.observations
            ],
        }
        for track in result.tracks
    ]
    output.write_text(json.dumps({"tracks": tracks}))


def write_dataset_file(
    paths: Sequence[Path], frames: list[dict], calibration, result, config, output: Path
) -> None:
    """Run FR-8 on FR-5's tracks and write a schema 0.2.0 dataset for FR-9."""
    import cv2

    from src.dataset.io import write_dataset
    from src.dataset.schema import (
        ClipMetadata,
        CourtSide,
        Dataset,
        Frame,
        Player,
        PlayerObservation,
        PlayerRole,
        Size,
        Team,
    )
    from src.teams.separator import TeamSeparator

    teams = TeamSeparator(config).separate(result.tracks)
    for note in teams.notes:
        print(f"FR-8: {note}")
    height, width = cv2.imread(str(paths[0])).shape[:2]
    frame_rate = 1.0 / (frames[1]["timestamp"] - frames[0]["timestamp"])
    dataset = Dataset(
        clip=ClipMetadata(
            id=paths[0].parent.name,
            source_file=str(paths[0].parent),
            duration=len(frames) / frame_rate,
            frame_rate=frame_rate,
            resolution=Size(width=width, height=height),
        ),
        calibration=calibration.as_calibration(),
        frames=[Frame(index=f["index"], timestamp=f["timestamp"], ball_position=None) for f in frames],
        observations=[
            PlayerObservation(
                frame_index=observation.frame_index,
                track_id=track.track_id,
                bounding_box=observation.box,
                court_position=observation.court_position,
            )
            for track in result.tracks
            for observation in track.observations
        ],
        players=[
            Player(
                track_id=verdict.track_id,
                team=verdict.team,
                role=PlayerRole.LIBERO if verdict.is_libero else None,
            )
            for verdict in teams.tracks
        ],
        teams=(
            [Team(side=CourtSide.NEAR, is_analysed=True), Team(side=CourtSide.FAR, is_analysed=False)]
            if teams.is_resolved
            else []
        ),
    )
    write_dataset(dataset, output)


def draw(paths: Sequence[Path], first_index: int, result, every: int, output: Path) -> None:
    """Draw each track's box, id and trail on a grid of frames and save it."""
    import cv2
    import numpy

    tiles = []
    for offset in range(0, len(paths), every):
        frame_index = first_index + offset
        canvas = cv2.imread(str(paths[offset]))
        for track in result.tracks:
            colour = TRACK_COLOURS[(track.track_id - 1) % len(TRACK_COLOURS)]
            trail = [o for o in track.observations if o.frame_index <= frame_index]
            for before, after in zip(trail, trail[1:]):
                cv2.line(
                    canvas,
                    (int(before.centre.x), int(before.box.y + before.box.height)),
                    (int(after.centre.x), int(after.box.y + after.box.height)),
                    colour,
                    2,
                )
            now = [o for o in trail if o.frame_index == frame_index]
            for observation in now:
                box = observation.box
                cv2.rectangle(
                    canvas,
                    (int(box.x), int(box.y)),
                    (int(box.x + box.width), int(box.y + box.height)),
                    colour,
                    2,
                )
                cv2.putText(
                    canvas, str(track.track_id), (int(box.x), int(box.y) - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, colour, 2, cv2.LINE_AA,
                )
        cv2.putText(
            canvas, f"frame {frame_index}", (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3, cv2.LINE_AA,
        )
        tiles.append(cv2.resize(canvas, None, fx=TILE_SCALE, fy=TILE_SCALE))

    blank = numpy.zeros_like(tiles[0])
    while len(tiles) % TILES_ACROSS:
        tiles.append(blank)
    rows = [
        numpy.hstack(tiles[start:start + TILES_ACROSS])
        for start in range(0, len(tiles), TILES_ACROSS)
    ]
    cv2.imwrite(str(output), numpy.vstack(rows))


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Calibrate, detect, write the detections file, and optionally draw tracks."""
    parser = argparse.ArgumentParser(prog="python -m tools.track_players")
    parser.add_argument("frames", type=Path, nargs="+", help="consecutive frames, in order")
    parser.add_argument("--calibration-frames", type=Path, nargs="+", required=True)
    parser.add_argument("--first-index", type=int, default=0, help="clip index of the first frame")
    parser.add_argument("--frame-rate", type=float, default=30.0)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--output", type=Path, default=Path("detections.json"))
    parser.add_argument("--batch", type=int, default=50)
    parser.add_argument("--tracks", type=Path, default=None, help="write FR-5's tracks for FR-8")
    parser.add_argument("--dataset", type=Path, default=None, help="run FR-8 and write a dataset for FR-9")
    parser.add_argument("--overlay", type=Path, default=None)
    parser.add_argument("--every", type=int, default=15, help="frames between overlay tiles")
    arguments = parser.parse_args(argv)

    config = load_config(arguments.config)
    court = CourtModel()
    calibration = calibrate(arguments.calibration_frames, config, court)
    if calibration is None:
        return 1
    transform = calibration.transform

    detections, continuations = detect(
        arguments.frames, arguments.first_index, transform, config, arguments.batch
    )
    frames = [
        {"index": arguments.first_index + offset,
         "timestamp": (arguments.first_index + offset) / arguments.frame_rate}
        for offset in range(len(arguments.frames))
    ]
    arguments.output.write_text(
        json.dumps({"frames": frames, "detections": detections, "continuations": continuations})
    )
    print(
        f"FR-2: {len(detections)} detections and {len(continuations)} continuations "
        f"over {len(frames)} frames; wrote {arguments.output}"
    )

    if arguments.tracks is not None or arguments.dataset is not None or arguments.overlay is not None:
        from src.track.cli import read_continuations, read_detections
        from src.track.tracker import PlayerTracker

        # Read back what was written, so the tracks are exactly what FR-5's own
        # CLI would produce from the same file.
        result = PlayerTracker(config).track(
            *read_detections(arguments.output), read_continuations(arguments.output)
        )
        for note in result.notes:
            print(f"FR-5: {note}")
        if arguments.tracks is not None:
            write_tracks(result, arguments.tracks)
            print(f"FR-5: {len(result.tracks)} tracks; wrote {arguments.tracks}")
        if arguments.dataset is not None:
            write_dataset_file(
                arguments.frames, frames, calibration, result, config, arguments.dataset
            )
            print(f"wrote {arguments.dataset}")
        if arguments.overlay is not None:
            draw(arguments.frames, arguments.first_index, result, arguments.every, arguments.overlay)
            print(f"wrote {arguments.overlay}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
