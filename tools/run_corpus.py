"""
Run the whole pipeline over the clip corpus, clip by clip, resumably.

    python -m tools.run_corpus [--clip SUBSTRING] [--limit N] [--force] [--include-flagged]

For every clip in ``corpus/clips.csv`` that is not marked ``usable`` "no", and
has no ``CHECK:`` note unless ``--include-flagged``:

1. **One decode, one YOLO pass, cached.** The rally's frames (``first_frame`` to
   ``last_frame``) are read straight from the ``.mp4``; nothing is written as an
   image. Each frame goes through YOLO once at ``ball.min_confidence``, which
   returns the people and the balls together; FR-2 drops people under its own
   threshold (measured 2026-12-15 on 40 frames of both matches: the people
   above 0.2 are identical to FR-2's own pass at 0.2). Each person's torso
   colour is measured from the frame then. All of it goes to
   ``data/derived/<clip_id>/raw.json``, keyed by the clip's checksum, its rally
   frames, the weights and the keys the pass reads (``SCAN_KEYS``), so a rerun
   after any other threshold change skips YOLO. The config fingerprint covers
   the config file only: a changed stage needs ``--force``.
2. **The chain, from the cache:** FR-4 and FR-6/7 on every ``STILL_EVERY``-th
   frame (re-decoded, cheap), FR-2 on the cached people, FR-5, FR-8, then FR-29,
   FR-10, FR-3 on the cached balls, and FR-30, each writing into the dataset as
   its CLI's ``--write`` would.
3. ``data/derived/<clip_id>/dataset.json`` and ``summary.json``. A clip whose
   summary matches its checksum and the config file is skipped unless
   ``--force``. An exception in one clip is written to its ``error.txt`` and the
   run goes on.

At the end ``data/derived/corpus_run.csv`` holds one row per clip run: what each
stage found, beside the developer's labels.

This is a tool, not a stage: ``tools/`` is the one place allowed to import every
stage, and it stands in for the runner (FR-21).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
import traceback
from pathlib import Path
from typing import Any, Optional, Sequence

from src.config.loader import DEFAULT_CONFIG_PATH, load_config

CORPUS = Path("corpus/clips.csv")
DATA = Path("data")
DERIVED = DATA / "derived"
CACHE_VERSION = 1
# FR-4 and FR-6/7 were verified on rally_0001 with stills every 22 frames.
STILL_EVERY = 22


class CachedPeople:
    """FR-2's detector, answered from the cache: the 'image' is the frame index."""

    def __init__(self, people: dict[int, list]) -> None:
        self._people = people

    def people(self, index: int) -> list:
        """Return the cached people of one frame."""
        return [(box, confidence) for box, confidence, _ in self._people.get(index, [])]


class Observed:
    """A detection as FR-5 reads it: FR-2's box and position with its colour."""

    def __init__(self, detection: Any, appearance: Sequence[float]) -> None:
        self.frame_index = detection.frame_index
        self.box = detection.box
        self.court_position = detection.court_position
        self.appearance = tuple(appearance)


def fingerprint(path: Path) -> str:
    """Return a short hash of the config file, so a changed threshold reruns the chain."""
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


SCAN_KEYS = (
    "ball.min_confidence",
    "track.torso_top_fraction",
    "track.torso_bottom_fraction",
    "track.torso_width_fraction",
)


def scan_settings(config) -> dict:
    """Return everything the YOLO pass depends on besides the clip itself."""
    from src.detect.yolo import DEFAULT_WEIGHTS

    return {"weights": DEFAULT_WEIGHTS, **{key: config.get(key) for key in SCAN_KEYS}}


def scan(clip_path: Path, first: int, last: int, config) -> dict:
    """Decode the rally once, run YOLO once per frame and measure each torso colour."""
    import cv2

    from src.detect.ball import BallTracker
    from src.detect.yolo import DEFAULT_WEIGHTS, YoloDetector
    from src.track.appearance import TorsoColour

    yolo = YoloDetector(confidence=BallTracker(config).min_confidence)
    colour = TorsoColour(config)
    capture = cv2.VideoCapture(str(clip_path))
    fps = capture.get(cv2.CAP_PROP_FPS)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    capture.set(cv2.CAP_PROP_POS_FRAMES, first)
    people: dict[str, list] = {}
    balls: dict[str, list] = {}
    index = first
    while index <= last:
        ok, image = capture.read()
        if not ok:
            break
        found_people, found_balls = yolo.people_and_balls(image)
        people[str(index)] = [
            [box.x, box.y, box.width, box.height, confidence, *colour.measure(image, box)]
            for box, confidence in found_people
        ]
        balls[str(index)] = [[b.x, b.y, b.width, b.height, c] for b, c in found_balls]
        index += 1
    capture.release()
    return {
        "version": CACHE_VERSION, "weights": DEFAULT_WEIGHTS, "fps": fps,
        "width": width, "height": height, "first": first, "last": last,
        "decoded_last": index - 1, "people": people, "balls": balls,
    }


def stills(clip_path: Path, frames: Sequence[int]) -> list:
    """Decode the calibration stills again; seeking a handful of frames is cheap."""
    import cv2

    capture = cv2.VideoCapture(str(clip_path))
    images = []
    for index in frames:
        capture.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, image = capture.read()
        if ok:
            images.append(image)
    capture.release()
    return images


def run_clip(row: dict, config, config_print: str, force: bool) -> dict:
    """Run every stage on one clip and return its summary."""
    from src.calibration.calibration import CourtCalibration
    from src.court.detector import CourtDetector
    from src.courtmodel.model import CourtModel
    from src.dataset.io import write_dataset
    from src.dataset.schema import (
        ClipMetadata, CourtSide, Dataset, Frame, Player, PlayerObservation,
        PlayerRole, Point, Rect, Size, Team,
    )
    from src.detect.ball import BallCandidate, BallTracker, apply_ball
    from src.detect.detector import PlayerDetector
    from src.serve.detector import ServeDetector, apply_serve
    from src.setcontact.detector import SetContactDetector, apply_set_contact
    from src.setter.identifier import SetterIdentifier, apply_roles
    from src.teams.separator import TeamSeparator
    from src.track.tracker import PlayerTracker
    from tools.overlay_court import boundary_from_detection, checks_from_detection

    out = DERIVED / row["clip_id"]
    out.mkdir(parents=True, exist_ok=True)
    summary_path = out / "summary.json"
    if summary_path.exists() and not force:
        old = json.loads(summary_path.read_text())
        if old.get("sha256") == row["sha256"] and old.get("config") == config_print:
            return {**old, "cached": True}

    started = time.time()
    summary: dict[str, Any] = {"clip_id": row["clip_id"], "sha256": row["sha256"], "config": config_print}
    clip_path = DATA / row["file"]
    first, last = int(row["first_frame"]), int(row["last_frame"])

    cache_path = out / "raw.json"
    raw = json.loads(cache_path.read_text()) if cache_path.exists() else None
    settings = scan_settings(config)
    if raw is None or (
        raw.get("sha256"), raw.get("version"), raw.get("first"), raw.get("last"), raw.get("settings")
    ) != (row["sha256"], CACHE_VERSION, first, last, settings):
        raw = scan(clip_path, first, last, config)
        raw["sha256"] = row["sha256"]
        raw["settings"] = settings
        cache_path.write_text(json.dumps(raw))
        summary["yolo_seconds"] = round(time.time() - started, 1)

    fps = raw["fps"]
    summary["fps"] = fps
    court = CourtModel()
    frame_indices = list(range(first, raw["decoded_last"] + 1))
    timestamps = {k: k / fps for k in frame_indices}
    size = Size(width=raw["width"], height=raw["height"])

    detection = CourtDetector(config, court=court).detect(
        stills(clip_path, frame_indices[::STILL_EVERY]), size
    )
    summary["fr4_confidence"] = round(detection.confidence, 3)
    boundary = boundary_from_detection(detection)
    if boundary is None:
        summary["status"] = "no calibration: a bounding line is missing"
        return finish(summary, summary_path, started)
    calibration = CourtCalibration(config, court=court).calibrate(
        boundary,
        checks=checks_from_detection(detection, court),
        detection_confidence=detection.confidence,
    )
    summary["fr67_confidence"] = round(calibration.confidence, 3)
    if not calibration.is_resolved:
        summary["status"] = "no calibration: " + " | ".join(calibration.notes)[:300]
        return finish(summary, summary_path, started)

    people = {
        int(k): [(Rect(x=x, y=y, width=w, height=h), c, (a, b)) for x, y, w, h, c, a, b in boxes]
        for k, boxes in raw["people"].items()
    }
    colours = {(k, box): colour for k, boxes in people.items() for box, _, colour in boxes}
    found = PlayerDetector(config, court=court).detect(
        frame_indices, calibration.transform, detector=CachedPeople(people),
        frame_indices=frame_indices,
    )
    observe = lambda d: Observed(d, colours[(d.frame_index, d.box)])  # noqa: E731
    tracking = PlayerTracker(config, court=court).track(
        [observe(d) for d in found.detections], timestamps,
        [observe(d) for d in found.continuations],
    )
    summary["tracks"] = len(tracking.tracks)
    teams = TeamSeparator(config).separate(tracking.tracks)
    summary["fr8_resolved"] = teams.is_resolved
    summary["libero_found"] = any(v.is_libero for v in teams.tracks)
    dataset = Dataset(
        clip=ClipMetadata(
            id=row["clip_id"], source_file=row["file"], duration=len(frame_indices) / fps,
            frame_rate=fps, resolution=size,
        ),
        calibration=calibration.as_calibration(),
        frames=[Frame(index=k, timestamp=timestamps[k]) for k in frame_indices],
        observations=[
            PlayerObservation(
                frame_index=o.frame_index, track_id=track.track_id,
                bounding_box=o.box, court_position=o.court_position,
            )
            for track in tracking.tracks
            for o in track.observations
        ],
        players=[
            Player(track_id=v.track_id, team=v.team, role=PlayerRole.LIBERO if v.is_libero else None)
            for v in teams.tracks
        ],
        teams=(
            [Team(side=CourtSide.NEAR, is_analysed=True), Team(side=CourtSide.FAR, is_analysed=False)]
            if teams.is_resolved
            else []
        ),
    )
    if not teams.is_resolved:
        summary["status"] = "no teams: " + " | ".join(teams.notes)[:300]
        write_dataset(dataset, out / "dataset.json")
        return finish(summary, summary_path, started)

    serve = ServeDetector(config, court=court).detect(dataset)
    dataset = apply_serve(dataset, serve)
    summary["serve_contact"] = serve.contact_frame
    setter = SetterIdentifier(config, court=court).identify(dataset)
    dataset = apply_roles(dataset, setter)
    summary["setter_track"] = setter.setter_track
    ball = BallTracker(config).track(
        [
            BallCandidate(frame_index=int(k), position=Point(x=x + w / 2.0, y=y + h / 2.0), confidence=c)
            for k, boxes in raw["balls"].items()
            for x, y, w, h, c in boxes
        ],
        timestamps,
    )
    dataset = apply_ball(dataset, ball)
    summary["ball_coverage"] = round(ball.coverage, 3)
    contact = SetContactDetector(config).detect(dataset)
    dataset = apply_set_contact(dataset, contact)
    summary["set_contact"] = contact.set_contact
    summary["setter_touched"] = contact.setter_touched
    summary["status"] = "ok"
    summary["notes"] = {
        "fr29": serve.notes[0][:300] if serve.notes else "",
        "fr10": setter.notes[0][:300] if setter.notes else "",
        "fr30": contact.notes[0][:300] if contact.notes else "",
    }
    write_dataset(dataset, out / "dataset.json")
    return finish(summary, summary_path, started)


def finish(summary: dict, path: Path, started: float) -> dict:
    """Record the clip's run time and write its summary."""
    summary["seconds"] = round(time.time() - started, 1)
    path.write_text(json.dumps(summary, indent=2))
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run every selected clip; 0 when the run finished, whatever the clips found."""
    parser = argparse.ArgumentParser(prog="python -m tools.run_corpus")
    parser.add_argument("--clip", default=None, help="only clips whose id contains this")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--force", action="store_true", help="rerun clips already done")
    parser.add_argument("--include-flagged", action="store_true", help="also run CHECK: clips")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    arguments = parser.parse_args(argv)

    config = load_config(arguments.config)
    config_print = fingerprint(arguments.config)
    chosen = [
        row for row in csv.DictReader(CORPUS.open())
        if row["usable"].strip().lower() != "no"
        and (arguments.include_flagged or not row["notes"].startswith("CHECK:"))
        and (arguments.clip is None or arguments.clip in row["clip_id"])
    ][: arguments.limit]

    results = []
    for number, row in enumerate(chosen, start=1):
        try:
            summary = run_clip(row, config, config_print, arguments.force)
        except Exception as error:  # one clip's failure must not stop the corpus
            summary = {"clip_id": row["clip_id"], "status": f"error: {type(error).__name__}: {error}"}
            (DERIVED / row["clip_id"]).mkdir(parents=True, exist_ok=True)
            (DERIVED / row["clip_id"] / "error.txt").write_text(traceback.format_exc())
        results.append((row, summary))
        print(
            f"[{number}/{len(chosen)}] {row['clip_id']}: {summary.get('status', '')[:80]}"
            f"{' (cached)' if summary.get('cached') else ''}; set {summary.get('set_contact')}, "
            f"touched {summary.get('setter_touched')}, {summary.get('seconds', 0)} s",
            flush=True,
        )

    table = DERIVED / "corpus_run.csv"
    with table.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "clip_id", "status", "fr67_confidence", "tracks", "libero_found", "serve_contact",
            "setter_track", "ball_coverage", "set_contact", "set_contact_s", "setter_touched",
            "label_set_time_s", "label_rotation", "label_near_team",
        ])
        for row, s in results:
            contact = s.get("set_contact")
            writer.writerow([
                row["clip_id"], s.get("status"), s.get("fr67_confidence"), s.get("tracks"),
                s.get("libero_found"), s.get("serve_contact"), s.get("setter_track"),
                s.get("ball_coverage"), contact,
                None if contact is None else round(contact / s["fps"], 2),
                s.get("setter_touched"), row["set_time_s"], row["rotation"], row["near_team"],
            ])
    print(f"wrote {table}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
