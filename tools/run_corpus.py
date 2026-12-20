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
   after any other threshold change skips YOLO. A frame wider than
   ``sampling.max_frame_width_pixels`` is shrunk to it, keeping its aspect,
   before YOLO, the torso colour and FR-4 see it: every pixel threshold was
   measured at 1280x720. The cache records the size it was scanned at and is
   reused only at the size the config now gives, so a clip already that size
   keeps its cache when the key is added or changed. The config fingerprint covers
   the config file only: a changed stage needs ``--force``.
2. **The chain, from the cache:** FR-4 and FR-6/7 on every ``STILL_EVERY``-th
   frame (re-decoded, cheap), FR-2 on the cached people, FR-5, FR-8, FR-3 on
   the cached balls (before FR-29, which falls back on the ball when it finds no
   server's jump), then FR-29, FR-10, FR-30, FR-31 and FR-32, each writing into
   the dataset as its CLI's ``--write`` would. FR-32 is the one stage after the
   scan that runs a model: on the frames it names (about 30 a clip with a set),
   re-decoded and fitted like the stills, through one pose model per run.
   Each clip's summary records the confidences of FR-6/7, FR-5, FR-8, FR-29
   and FR-10 (``fr67_confidence``, ``fr5_confidence``, ``fr8_confidence``,
   ``fr29_confidence``, ``fr10_confidence``) for the rally runner.
   FR-33 then measures the setter's net distance and shoulder orientation from
   the dataset; they go to the summary and the table, not the dataset.
3. ``data/derived/<clip_id>/dataset.json`` and ``summary.json``. A clip whose
   summary matches its checksum and the config file is skipped unless
   ``--force``. An exception in one clip is written to its ``error.txt`` and the
   run goes on.

At the end ``data/derived/corpus_run.csv`` holds one row per clip run: what each
stage found, beside the developer's labels.

A clip where FR-29 finds the analysed (near) team serving is outside section 1
and stops there, status starting ``NEAR_SERVE_STATUS``. The run then writes
``PROPOSAL`` into its ``proposed`` column in ``clips.csv`` -- a proposal only,
which the developer approves by setting ``usable`` "no"; the runner skips a clip
on ``usable`` alone. Decided by the developer 2026-12-15: first built to set
``usable`` itself, then changed the same day to propose and be approved.

Where FR-31 finds the attack, the run writes its zone (LEFT, MIDDLE or RIGHT)
into the ``proposed_direction`` column of ``clips.csv``; the developer approves
it by copying it into ``set_direction``, by decision 2026-12-15. Like the
``proposed`` column it follows the latest run of each clip.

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
NEAR_SERVE_STATUS = "analysed team serves"
PROPOSED_COLUMN = "proposed"
PROPOSAL = "no: near team serves (FR-29)"
DIRECTION_COLUMN = "proposed_direction"
WIDTH_KEY = "sampling.max_frame_width_pixels"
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


def max_frame_width(config) -> int:
    """Read ``WIDTH_KEY``: a whole number of pixels above zero, else ``ValueError``."""
    value = config.get(WIDTH_KEY)
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{WIDTH_KEY} must be a whole number of pixels above zero, got {value!r}")
    return value


def analysis_size(width: int, height: int, max_width: int) -> tuple[int, int]:
    """Return the size a ``width`` x ``height`` frame is analysed at.

    Unchanged when it is no wider than ``max_width``; otherwise ``max_width``
    wide, the height scaled with it and rounded to the nearest pixel, never
    below one: a frame many times wider than tall must not vanish.
    """
    if width <= max_width:
        return width, height
    return max_width, max(1, round(height * max_width / width))


def fit(image: Any, max_width: int) -> Any:
    """Return the frame at its analysis size, shrunk by area averaging if needed."""
    import cv2

    height, width = image.shape[:2]
    size = analysis_size(width, height, max_width)
    if size == (width, height):
        return image
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


def source_size(clip_path: Path) -> tuple[int, int]:
    """Return a clip's frame size as its first decoded frame has it.

    The decoded frame, not the header: the header is a claim, as its frame
    count is (section 6), and the frames are what get resized. Raises
    ``FileNotFoundError`` when the clip cannot be opened or no frame decodes:
    read as 0 x 0, it would fail the cache check and replace a good cache with
    an empty scan.
    """
    import cv2

    capture = cv2.VideoCapture(str(clip_path))
    try:
        if not capture.isOpened():
            raise FileNotFoundError(f"cannot open {clip_path}")
        ok, image = capture.read()
        if not ok:
            raise FileNotFoundError(f"cannot decode a frame of {clip_path}")
        height, width = image.shape[:2]
        return width, height
    finally:
        capture.release()


def scan(clip_path: Path, first: int, last: int, config) -> dict:
    """Decode the rally once, run YOLO once per frame and measure each torso colour.

    Each frame is first brought to its analysis size (``fit``); ``width`` and
    ``height`` in the result are that size, which every box is in, read off the
    first frame decoded and fitted, the header's only when none decodes.
    """
    import cv2

    from src.detect.ball import BallTracker
    from src.detect.yolo import DEFAULT_WEIGHTS, YoloDetector
    from src.track.appearance import TorsoColour

    yolo = YoloDetector(confidence=BallTracker(config).min_confidence)
    colour = TorsoColour(config)
    max_width = max_frame_width(config)
    capture = cv2.VideoCapture(str(clip_path))
    fps = capture.get(cv2.CAP_PROP_FPS)
    width, height = analysis_size(
        int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
        int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        max_width,
    )
    capture.set(cv2.CAP_PROP_POS_FRAMES, first)
    people: dict[str, list] = {}
    balls: dict[str, list] = {}
    index = first
    while index <= last:
        ok, image = capture.read()
        if not ok:
            break
        image = fit(image, max_width)
        if index == first:
            height, width = image.shape[:2]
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


def stills(clip_path: Path, frames: Sequence[int], max_width: int) -> list:
    """Decode the calibration stills again, at their analysis size; seeking is cheap."""
    import cv2

    capture = cv2.VideoCapture(str(clip_path))
    images = []
    for index in frames:
        capture.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, image = capture.read()
        if ok:
            images.append(fit(image, max_width))
    capture.release()
    return images


def run_clip(row: dict, config, config_print: str, force: bool) -> dict:
    """Run every stage on one clip and return its summary."""
    from src.attack.detector import AttackDetector, apply_attack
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
    from src.detect.pose import PoseResult, SetterPose, apply_pose
    from src.features.extractor import FeatureExtractor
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
    max_width = max_frame_width(config)
    if raw is None or (
        raw.get("sha256"), raw.get("version"), raw.get("first"), raw.get("last"), raw.get("settings"),
        (raw.get("width"), raw.get("height")),
    ) != (
        row["sha256"], CACHE_VERSION, first, last, settings,
        analysis_size(*source_size(clip_path), max_width),
    ):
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
        stills(clip_path, frame_indices[::STILL_EVERY], max_width), size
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
    player_detector = PlayerDetector(config, court=court)
    found = player_detector.detect(
        frame_indices, calibration.transform, detector=CachedPeople(people),
        frame_indices=frame_indices,
    )
    observe = lambda d: Observed(d, colours[(d.frame_index, d.box)])  # noqa: E731
    tracking = PlayerTracker(config, court=court).track(
        [observe(d) for d in found.detections], timestamps,
        [observe(d) for d in found.continuations],
    )
    summary["tracks"] = len(tracking.tracks)
    summary["fr5_confidence"] = round(tracking.confidence, 3)
    teams = TeamSeparator(config).separate(tracking.tracks)
    summary["fr8_resolved"] = teams.is_resolved
    summary["fr8_confidence"] = round(teams.confidence, 3)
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

    ball = BallTracker(config).track(
        [
            BallCandidate(frame_index=int(k), position=Point(x=x + w / 2.0, y=y + h / 2.0), confidence=c)
            for k, boxes in raw["balls"].items()
            for x, y, w, h, c in boxes
        ],
        timestamps,
        {
            k: [box for box, c, _ in boxes if c >= player_detector.confidence_threshold]
            for k, boxes in people.items()
        },
    )
    dataset = apply_ball(dataset, ball)
    summary["ball_coverage"] = round(ball.coverage, 3)
    serve = ServeDetector(config, court=court).detect(dataset)
    dataset = apply_serve(dataset, serve)
    summary["serve_contact"] = serve.contact_frame
    summary["fr29_confidence"] = round(serve.confidence, 3)
    if serve.serving_side is dataset.analysed_team().side:
        summary["status"] = f"{NEAR_SERVE_STATUS}: " + " | ".join(serve.notes)[:300]
        write_dataset(dataset, out / "dataset.json")
        return finish(summary, summary_path, started)
    setter = SetterIdentifier(config, court=court).identify(dataset)
    dataset = apply_roles(dataset, setter)
    summary["setter_track"] = setter.setter_track
    summary["fr10_confidence"] = round(setter.confidence, 3)
    contact = SetContactDetector(config, court=court).detect(dataset)
    dataset = apply_set_contact(dataset, contact)
    summary["set_contact"] = contact.set_contact
    summary["setter_touched"] = contact.setter_touched
    if contact.named_by_ball:
        summary["setter_track"] = contact.setter_track
        summary["setter_named_by_ball"] = True
    attack = AttackDetector(config, court=court).detect(dataset)
    dataset = apply_attack(dataset, attack)
    summary["attack_contact"] = attack.attack_contact
    summary["attack_track"] = attack.attack_track
    summary["attack_zone"] = attack.attack_zone
    poser = SetterPose(config)
    needed = poser.frames_needed(dataset)
    images = {}
    for index in needed:
        decoded = stills(clip_path, [index], max_width)
        if decoded:
            images[index] = decoded[0]
    if len(images) < len(needed):
        # Footage, not wiring: measured on part of its window a pose would be
        # a claim about frames nobody looked at.
        pose = PoseResult(
            is_resolved=False,
            notes=(f"{len(needed) - len(images)} of the {len(needed)} frames FR-32 needs did not decode",),
        )
    else:
        pose = poser.measure(dataset, images, pose_model(poser.min_confidence) if needed else None)
    dataset = apply_pose(dataset, pose)
    summary["posed_frames"] = len(pose.poses)
    features = FeatureExtractor(config, court=court).extract(dataset)
    summary["net_distance"] = None if features.net_distance is None else round(features.net_distance, 3)
    summary["position_window"] = features.position_window
    summary["lateral_position"] = (
        None if features.lateral_position is None else round(features.lateral_position, 3)
    )
    summary["shoulder_angle"] = None if features.shoulder_angle is None else round(features.shoulder_angle, 2)
    summary["shoulder_consistency"] = (
        None if features.shoulder_consistency is None else round(features.shoulder_consistency, 3)
    )
    summary["shoulder_frames"] = features.shoulder_frames
    summary["status"] = "ok"
    summary["notes"] = {
        "fr29": serve.notes[0][:300] if serve.notes else "",
        "fr10": setter.notes[0][:300] if setter.notes else "",
        "fr30": contact.notes[0][:300] if contact.notes else "",
        "fr31": attack.notes[0][:300] if attack.notes else "",
        "fr32": pose.notes[0][:300] if pose.notes else "",
        "fr33": features.notes[0][:300] if features.notes else "",
    }
    write_dataset(dataset, out / "dataset.json")
    return finish(summary, summary_path, started)


_POSE_MODELS: dict[float, Any] = {}


def pose_model(confidence: float) -> Any:
    """Return FR-32's pose model, loaded once per run and confidence."""
    if confidence not in _POSE_MODELS:
        from src.detect.yolo import YoloPose

        _POSE_MODELS[confidence] = YoloPose(confidence=confidence)
    return _POSE_MODELS[confidence]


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
    max_frame_width(config)  # a bad limit fails here, not once per clip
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
            f"touched {summary.get('setter_touched')}, attack {summary.get('attack_zone')}, "
            f"{summary.get('seconds', 0)} s",
            flush=True,
        )

    table = DERIVED / "corpus_run.csv"
    with table.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "clip_id", "status", "fr67_confidence", "tracks", "libero_found", "serve_contact",
            "setter_track", "ball_coverage", "set_contact", "set_contact_s", "setter_touched",
            "attack_contact", "attack_zone", "posed_frames",
            "net_distance", "lateral_position", "shoulder_angle", "shoulder_consistency", "shoulder_frames",
            "position_window", "setter_named_by_ball",
            "label_set_time_s", "label_rotation", "label_near_team", "label_set_direction",
        ])
        for row, s in results:
            contact = s.get("set_contact")
            writer.writerow([
                row["clip_id"], s.get("status"), s.get("fr67_confidence"), s.get("tracks"),
                s.get("libero_found"), s.get("serve_contact"), s.get("setter_track"),
                s.get("ball_coverage"), contact,
                None if contact is None else round(contact / s["fps"], 2),
                s.get("setter_touched"), s.get("attack_contact"), s.get("attack_zone"),
                s.get("posed_frames"), s.get("net_distance"), s.get("lateral_position"), s.get("shoulder_angle"),
                s.get("shoulder_consistency"), s.get("shoulder_frames"),
                s.get("position_window"),
                bool(s.get("setter_named_by_ball")) if "setter_touched" in s else None,
                row["set_time_s"], row["rotation"], row["near_team"], row["set_direction"],
            ])
    print(f"wrote {table}")
    proposed = mark_near_serves(results)
    if proposed:
        print(
            f"proposed {proposed} clip(s) as unusable in {CORPUS}'s {PROPOSED_COLUMN} "
            f"column ({PROPOSAL}); set usable to no to approve"
        )
    directions = propose_directions(results)
    if directions:
        print(
            f"proposed a set direction for {directions} clip(s) in {CORPUS}'s "
            f"{DIRECTION_COLUMN} column; copy it into set_direction to approve"
        )
    return 0


def mark_near_serves(results: Sequence[tuple[dict, dict]]) -> int:
    """Propose the clips FR-29 found the near team serving as unusable; return how many.

    The proposal goes in the ``PROPOSED_COLUMN`` of the corpus file, added after
    the last column if missing and a clip was flagged, as ``PROPOSAL``; the developer approves it by
    setting ``usable`` "no". For every clip run it follows this run: written
    when the clip was flagged, cleared when it was not, so a wrong flag goes
    away when the clip is rerun. ``usable``, ``notes`` and the rows not run are
    written back as read. The file is rewritten only when a proposal changed or
    the column had to be added. Returns the clips flagged this run, whether or
    not their proposal was already in place.
    """
    serving = {
        row["clip_id"]
        for row, summary in results
        if str(summary.get("status", "")).startswith(NEAR_SERVE_STATUS)
    }
    _write_column(
        PROPOSED_COLUMN,
        {row["clip_id"] for row, _ in results},
        {clip_id: PROPOSAL for clip_id in serving},
    )
    return len(serving)


def propose_directions(results: Sequence[tuple[dict, dict]]) -> int:
    """Propose FR-31's attack zone as each clip's set direction; return how many.

    The zone goes in the ``DIRECTION_COLUMN`` of the corpus file, added after
    the last column if missing and a zone was found; the developer approves it by copying it into
    ``set_direction``. Like ``mark_near_serves`` it follows this run for every
    clip run, cleared where FR-31 found no attack, and leaves every other
    column and the rows not run as read.
    """
    zones = {
        row["clip_id"]: str(summary["attack_zone"])
        for row, summary in results
        if summary.get("attack_zone")
    }
    _write_column(DIRECTION_COLUMN, {row["clip_id"] for row, _ in results}, zones)
    return len(zones)


def _write_column(column: str, run: set, wanted: dict[str, str]) -> None:
    """Set one column of the corpus file for the clips run: ``wanted``'s value or empty.

    A missing column is added after the last, but only when there is a value
    to write: a run with nothing to propose leaves the file as it was. The file
    is rewritten only when a value changed or the column was added.
    """
    with CORPUS.open(newline="") as handle:
        reader = csv.DictReader(handle)
        fields = list(reader.fieldnames or [])
        rows = list(reader)
    changed = column not in fields
    if changed:
        if not any(clip_id in run for clip_id in wanted):
            return
        fields.append(column)
    for row in rows:
        current = row.get(column) or ""
        if row["clip_id"] not in run:
            row[column] = current
            continue
        value = wanted.get(row["clip_id"], "")
        if value != current:
            changed = True
        row[column] = value
    if changed:
        with CORPUS.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    raise SystemExit(main())
