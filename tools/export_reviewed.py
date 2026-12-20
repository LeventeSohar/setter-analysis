"""
Write the thesis's evaluation set, ``corpus/reviewed_features.csv``.

The 90 reviewed sets of the developer's net-shoulders study, one row each: the
clip, its match, the reviewed direction, the setter's net distance and lateral
position, where those came from, and his shoulder line's angle to the net at
the study's primary 100 ms cutoff (the ``paired`` estimator, read from
``pose-results/net-shoulders-90/results/``). Decided by the developer
2026-12-19: the 90 are the thesis's evaluation set. The study's files are
gitignored, so this table is what puts the evaluation set in git.

The setter's position
---------------------
Measured here for all 90 rows with one rule, the flight-90 study's footpoint
rule with one correction (decided by the developer 2026-12-19). On each frame
from ``WINDOW_START`` to ``WINDOW_END`` before the reviewed contact, the
setter's shoulder midpoint is taken from the study's motion-90 YOLO pose, or
its MediaPipe retry where YOLO has none, both shoulders scoring at least
``MIN_SHOULDER_SCORE`` (a weak YOLO pose loses the frame rather than fall back,
as in the study's ``measure.py``). Each cached YOLO person box (``data/derived/<clip>/
raw.json``) at least ``MIN_BOX_HEIGHT`` px tall and ``MIN_BOX_CONFIDENCE``
confident whose top part holds that midpoint is a candidate; its bottom-centre
is projected to the court, and a candidate whose foot lies outside the
setter's half (``MIN_NET_DISTANCE`` to ``MAX_NET_DISTANCE`` short of the net,
``MIN_LATERAL`` to ``MAX_LATERAL`` across) is dropped. The best remaining match
is taken if its cost is under ``MAX_COST``. With at least ``MIN_FOOTPOINTS``
footpoints the position is their per-axis median.

The correction: the study dropped the court bounds onto the best match after
choosing it, so where a far-side blocker's box overlapped the setter's
shoulders and won, the frame was lost though the setter's own box was a
candidate (rally_0044: all 8 frames read 0.5 m past the net). Bounds first
leaves 67 of the study's 70 positions identical and 3 within 0.074 m, and adds
3.

The transform is the study's for the clip (``metadata.json``, the study's own
calibration). A clip without one takes its match's medoid transform (from the
pipeline's FR-6/7 calibrations in ``data/derived``; ties to the first clip in
name order) (the calibrated clip of the match whose
court corners lie nearest the match's median corners) when the match's camera
is fixed: every calibrated clip's corners within ``MAX_CAMERA_DRIFT`` px of the
median. Measured 2026-12-19: Japan - Oman 5.4 px at most, USA - Bulgaria 4.8,
USA - Brazil a median 14 and up to 50, so USA - Brazil never lends one. The
lent transforms were checked by eye at 3x on four court points of each of the
6 clips that took one; 4 of them then have enough footpoints, so 4 rows say
``match`` and the other 2 ``missing``. ``position_source`` says which: ``own``, ``match
<clip>`` or ``missing``. The analysed team is always the near one, so the
lateral position is the court's x and the net distance the net's row minus
the foot's.

An unreadable or malformed file is refused, naming it, and the table is left
as it was. Within a readable pose or detection file the study's structure is
assumed (lists of joints ``[x, y, score]``, boxes ``[x, y, w, h, confidence,
...]``); those files are the study's and the pipeline's own output.

``contact_frame`` is the review's set contact frame (``review.csv``): proposed
by the review's ball-based screen and watched, not corrected, while the
developer approved the directions, so it shares FR-3's ball detections and is
not a fully independent reference for FR-30 (``tools/evaluate_contacts.py``).

A missing value is an empty cell. The angle is in degrees, -90 to 90, 0
parallel to the net; FR-34 turns it into the doubled angle's cosine and sine.

The pipeline's rows
-------------------
After the 90, by the developer's decision 2026-12-20 to grow the training
table: every set with an approved direction in ``corpus/clips.csv`` that is
not among the 90 and whose corpus run (``data/derived/corpus_run.csv``)
reached the setter's position, with FR-33's net distance and lateral position
and FR-30's contact frame. ``position_source`` says ``pipeline``, or
``pipeline early`` where FR-33 measured it in its earlier window; the review id
and the shoulder angle are empty, since FR-33's angle is not the study's
MediaPipe angle (CONTEXT.md section 6). A row from the held-out match
(``HELD_OUT``) is refused, so the table can never hold a test rally.

    python -m tools.export_reviewed
"""

from __future__ import annotations

import csv
import json
import math
import statistics
from pathlib import Path
from typing import Any, Optional, Sequence

from src.courtmodel.model import CourtModel
from src.dataset.schema import CourtSide, Point

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "pose-results" / "net-shoulders-90" / "results" / "measurements.csv"
METADATA = ROOT / "pose-results" / "net-shoulders-90" / "results" / "metadata.json"
REVIEW = ROOT / "pose-results" / "review-90" / "review.csv"
POSES = ROOT / "pose-results" / "motion-90" / "poses"
DERIVED = ROOT / "data" / "derived"
TABLE = ROOT / "corpus" / "reviewed_features.csv"
CLIPS = ROOT / "corpus" / "clips.csv"
RUN = DERIVED / "corpus_run.csv"
HELD_OUT = "jpn-usa-vnl2026"
DIRECTIONS = ("LEFT", "MIDDLE", "RIGHT")
CUTOFF_MS = "100"
SOURCE = "paired"
COLUMNS = (
    "clip_id", "match_id", "review_id", "direction", "net_distance", "lateral_position",
    "position_source", "shoulder_angle", "contact_frame",
)

# The flight-90 study's footpoint rule (pose-results/flight-90/code/measure.py).
WINDOW_START = -17
WINDOW_END = -10
MIN_SHOULDER_SCORE = 0.5
MIN_BOX_HEIGHT = 125
MIN_BOX_CONFIDENCE = 0.2
BOX_MARGIN = 8
SHOULDER_BAND = (0.04, 0.52)
SHOULDER_ROW = 0.235
CONFIDENCE_CREDIT = 0.12
MAX_COST = 0.29
MIN_LATERAL, MAX_LATERAL = -0.5, 9.5
MIN_NET_DISTANCE, MAX_NET_DISTANCE = 0.0, 8.0
MIN_FOOTPOINTS = 3
# A match lends its transform only when its camera is fixed.
MAX_CAMERA_DRIFT = 10.0
CORNERS = ((0.0, 0.0), (9.0, 0.0), (0.0, 18.0), (9.0, 18.0), (4.5, 9.0))

COURT = CourtModel()

Matrix = Sequence[Sequence[float]]


def number(text: str) -> str:
    """Return a finite number as written, or an empty cell."""
    if text == "" or not math.isfinite(float(text)):
        return ""
    return text


class ExportError(Exception):
    """A study file the table cannot be written from; the message names the file."""


def main() -> int:
    """Write the table from the study's files; 0 when written, 1 when a file is unusable."""
    try:
        return _write()
    except ExportError as error:
        print(f"error: {error}")
        return 1


def _write() -> int:
    """Write the table; raise ``ExportError`` naming the file at fault."""
    try:
        with STUDY.open(newline="") as handle:
            rows = [
                r for r in csv.DictReader(handle)
                if r["ms"] == CUTOFF_MS and r["source"] == SOURCE
            ]
        for r in rows:
            r["clip"], r["id"], r["direction"], r["angle_deg"]
    except (OSError, KeyError) as error:
        raise ExportError(f"{STUDY.relative_to(ROOT)} cannot be read: {error!r}") from error
    try:
        transforms = {m["clip"]: m["H"] for m in json.loads(METADATA.read_text())}
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise ExportError(f"{METADATA.relative_to(ROOT)} cannot be read: {error!r}") from error
    try:
        with REVIEW.open(newline="") as handle:
            contacts = {r["clip_id"]: int(r["frame"]) for r in csv.DictReader(handle)}
    except (OSError, ValueError, KeyError) as error:
        raise ExportError(f"{REVIEW.relative_to(ROOT)} cannot be read: {error!r}") from error
    lent = {match: match_transform(match) for match in {r["clip"].split("/")[0] for r in rows}}
    # Every cell is read before the table is opened, so a bad one leaves the
    # existing table as it was.
    table = []
    for r in sorted(rows, key=lambda r: r["clip"]):
        clip = r["clip"]
        transform, source = transforms.get(clip), "own"
        if transform is None and lent[clip.split("/")[0]] is not None:
            reference, transform = lent[clip.split("/")[0]]
            source = f"match {reference}"
        position = (
            setter_position(clip, r["id"], contacts.get(clip), transform)
            if transform is not None
            else None
        )
        table.append([
            clip, clip.split("/")[0], r["id"], r["direction"],
            "" if position is None else f"{position[1]:.3f}",
            "" if position is None else f"{position[0]:.3f}",
            "missing" if position is None else source,
            _cell(STUDY, r["angle_deg"]),
            "" if contacts.get(clip) is None else str(contacts[clip]),
        ])
    added = pipeline_rows({r["clip"] for r in rows})
    with TABLE.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(COLUMNS)
        writer.writerows(table)
        writer.writerows(added)
    print(f"wrote {len(rows) + len(added)} row(s) to {TABLE.relative_to(ROOT)}: "
          f"{len(rows)} from the study, {len(added)} from the pipeline")
    return 0


def pipeline_rows(study: set[str]) -> list[list[str]]:
    """Return the table rows for approved sets outside ``study`` that the pipeline measured.

    In clip order. A clip with an approved direction but no run row, or a run
    row with no net distance, is left out. Raise ``ExportError`` naming the
    file when one is unreadable, a direction is not LEFT, MIDDLE or RIGHT, a
    selected run cell is not a number, or a selected clip is from ``HELD_OUT``.
    """
    clips = _rows(CLIPS, ("clip_id", "match_id", "set_direction"))
    run = {r["clip_id"]: r for r in _rows(RUN, ("clip_id", "net_distance", "lateral_position",
                                                 "set_contact", "position_window"))}
    table = []
    for entry in sorted(clips, key=lambda e: e["clip_id"]):
        clip, direction = entry["clip_id"], entry["set_direction"].strip()
        if not direction or clip in study:
            continue
        if direction not in DIRECTIONS:
            raise ExportError(f"{CLIPS.relative_to(ROOT)}: {clip} has direction {direction!r}")
        found = run.get(clip)
        if found is None or not found["net_distance"].strip():
            continue
        if entry["match_id"] == HELD_OUT or clip.startswith(HELD_OUT + "/"):
            raise ExportError(f"{CLIPS.relative_to(ROOT)}: {clip} is from the held-out match {HELD_OUT}")
        distance = _cell(RUN, found["net_distance"].strip())
        lateral = _cell(RUN, found["lateral_position"].strip())
        contact = _cell(RUN, found["set_contact"].strip())
        early = found["position_window"].strip() == "early"
        table.append([
            clip, entry["match_id"], "", direction,
            "" if distance == "" else f"{float(distance):.3f}",
            "" if lateral == "" else f"{float(lateral):.3f}",
            "pipeline early" if early else "pipeline",
            "",
            "" if contact == "" else str(int(float(contact))),
        ])
    return table


def _rows(path: Path, columns: Sequence[str]) -> list[dict[str, str]]:
    """Return a CSV's rows; raise ``ExportError`` naming it when unreadable or short of a column."""
    try:
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            missing = [c for c in columns if c not in (reader.fieldnames or [])]
            if missing:
                raise ExportError(f"{path.relative_to(ROOT)} lacks the column(s) {', '.join(missing)}")
            return list(reader)
    except OSError as error:
        raise ExportError(f"{path.relative_to(ROOT)} cannot be read: {error!r}") from error


def setter_position(
    clip: str, review_id: str, contact: Optional[int], transform: Matrix
) -> Optional[tuple[float, float]]:
    """Return the setter's (lateral position, net distance) in metres, or None.

    None when the contact, the cached detections or the poses are missing, or
    fewer than ``MIN_FOOTPOINTS`` frames give a footpoint.
    """
    raw_path = DERIVED / clip / "raw.json"
    yolo_path = POSES / f"{review_id}-yolo.json"
    retry_path = POSES / f"{review_id}-retry.json"
    if contact is None or not (raw_path.exists() and yolo_path.exists() and retry_path.exists()):
        return None
    people = _load(raw_path, "people")
    yolo = _load(yolo_path)
    retry = _load(retry_path, "points")
    feet = []
    for offset in range(WINDOW_START, WINDOW_END + 1):
        foot = footpoint(
            _pose_at(yolo, offset) or _pose_at(retry, offset),
            people.get(str(contact + offset), []),
            transform,
        )
        if foot is not None:
            feet.append(foot)
    if len(feet) < MIN_FOOTPOINTS:
        return None
    return (
        statistics.median(f[0] for f in feet),
        statistics.median(f[1] for f in feet),
    )


def footpoint(
    pose: Optional[Sequence[Sequence[float]]], boxes: Sequence[Sequence[float]], transform: Matrix
) -> Optional[tuple[float, float]]:
    """Return one frame's (lateral position, net distance), or None.

    ``pose`` is the study's joint list (shoulders first, each ``[x, y, score]``);
    ``boxes`` are ``[x, y, width, height, confidence, ...]`` in image pixels.
    The court bounds drop a candidate before the best match is chosen.
    """
    if not pose or min(pose[0][2], pose[1][2]) < MIN_SHOULDER_SCORE:
        return None
    sx = (pose[0][0] + pose[1][0]) / 2
    sy = (pose[0][1] + pose[1][1]) / 2
    best: Optional[tuple[float, tuple[float, float]]] = None
    for box in boxes:
        x, y, w, h, confidence = box[:5]
        if h < MIN_BOX_HEIGHT or confidence < MIN_BOX_CONFIDENCE:
            continue
        if not (x - BOX_MARGIN <= sx <= x + w + BOX_MARGIN):
            continue
        if not (SHOULDER_BAND[0] * h <= sy - y <= SHOULDER_BAND[1] * h):
            continue
        foot = _project(transform, x + w / 2, y + h)
        if foot is None:
            continue
        lateral = COURT.distance_from_team_left(foot, CourtSide.NEAR)
        short = COURT.net_y - foot.y
        if not (MIN_LATERAL <= lateral <= MAX_LATERAL and MIN_NET_DISTANCE <= short <= MAX_NET_DISTANCE):
            continue
        cost = (
            abs(x + w / 2 - sx) / h + abs(y + SHOULDER_ROW * h - sy) / h
            - CONFIDENCE_CREDIT * confidence
        )
        if best is None or cost < best[0]:
            best = (cost, (lateral, short))
    if best is None or best[0] >= MAX_COST:
        return None
    return best[1]


def match_transform(match: str) -> Optional[tuple[str, list[list[float]]]]:
    """Return (clip, transform) of a fixed-camera match's medoid, or None.

    The medoid is the calibrated clip whose court corners lie nearest the
    match's median corners; None when any clip's corners lie more than
    ``MAX_CAMERA_DRIFT`` px from the median, or the match has no calibration.
    """
    items = []
    for path in sorted((DERIVED / match).glob("rally_*/dataset.json")):
        data = _load(path)
        if not isinstance(data, dict):
            raise ExportError(f"{path.relative_to(ROOT)} cannot be read: not a JSON object")
        calibration = data.get("calibration")
        if calibration:
            try:
                items.append((path.parent.name, calibration["transform"]))
            except (KeyError, TypeError) as error:
                raise ExportError(f"{path.relative_to(ROOT)} cannot be read: {error!r}") from error
    projected = []
    for clip, transform in items:
        inverse = _inverse(transform)
        corners = [_project(inverse, x, y) for x, y in CORNERS] if inverse else []
        if inverse and all(c is not None for c in corners):
            projected.append((clip, transform, corners))
    if not projected:
        return None
    median = [
        (
            statistics.median(p[2][k].x for p in projected),
            statistics.median(p[2][k].y for p in projected),
        )
        for k in range(len(CORNERS))
    ]
    drift = [
        max(math.dist((c.x, c.y), m) for c, m in zip(corners, median))
        for _, _, corners in projected
    ]
    if max(drift) > MAX_CAMERA_DRIFT:
        return None
    clip, transform, _ = projected[drift.index(min(drift))]
    return clip, transform


def _load(path: Path, key: Optional[str] = None) -> Any:
    """Return a JSON file, or its ``key``; raise ``ExportError`` naming a malformed file."""
    try:
        data = json.loads(path.read_text())
        return data if key is None else data[key]
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise ExportError(f"{path.relative_to(ROOT)} cannot be read: {error!r}") from error


def _pose_at(pose: Sequence[Any], offset: int) -> Any:
    """Return a study pose file's entry at a frame offset; its last entry is frame -1."""
    index = offset + len(pose)
    return pose[index] if 0 <= index < len(pose) else None


def _project(transform: Matrix, x: float, y: float) -> Optional[Point]:
    """Return an image point through a 3x3 transform, or None at infinity."""
    divisor = transform[2][0] * x + transform[2][1] * y + transform[2][2]
    if divisor == 0 or not math.isfinite(divisor):
        return None
    return Point(
        x=(transform[0][0] * x + transform[0][1] * y + transform[0][2]) / divisor,
        y=(transform[1][0] * x + transform[1][1] * y + transform[1][2]) / divisor,
    )


def _inverse(m: Matrix) -> Optional[list[list[float]]]:
    """Return a 3x3 matrix's inverse, or None when it is singular."""
    a, b, c = m[0]
    d, e, f = m[1]
    g, h, i = m[2]
    det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
    if det == 0 or not math.isfinite(det):
        return None
    return [
        [(e * i - f * h) / det, (c * h - b * i) / det, (b * f - c * e) / det],
        [(f * g - d * i) / det, (a * i - c * g) / det, (c * d - a * f) / det],
        [(d * h - e * g) / det, (b * g - a * h) / det, (a * e - b * d) / det],
    ]


def _cell(path: Path, text: str) -> str:
    """Return ``number(text)``, naming the file when the cell is not a number."""
    try:
        return number(text)
    except ValueError as error:
        raise ExportError(
            f"{path.relative_to(ROOT)} holds a cell that is not a number: {error}"
        ) from error


if __name__ == "__main__":
    raise SystemExit(main())
