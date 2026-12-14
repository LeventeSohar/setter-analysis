"""
Ball path (FR-3).

Finds the ball in every frame of a rally and joins the finds into paths, so a
later stage can read the touches off the ball's flight: the set is where the
ball falls onto the setter and rises again.

Deferred until 2026-12-14 because YOLO's ``sports ball`` class found zero to one
ball per still at its default confidence. Asked directly for that class at a low
confidence on consecutive frames, it finds the ball in 49-98% of the frames in
the 3 s after serve contact on the six rotation clips, as a smooth arc, along
with noise: a static object found at the same spot frame after frame, and faint
hits near the floor that jump hundreds of pixels between frames. The path is
what separates the two.

Positions are image pixels
--------------------------
The ball is in the air, off the plane FR-6/7's homography maps, so a court
position for it would be meaningless. Every position here, and the
``frames[].ballPosition`` this stage writes, is the centre of the ball's box in
image pixels (schema 0.3.0, documented 2026-12-14).

Candidates and paths
--------------------
A candidate is every box of the ball class at or above ``ball.min_confidence``.
Paths are built frame by frame. A live path may take a candidate within
``ball.max_speed_pixels_per_second`` times the time since its last point; pairs
are taken cheapest first, which is enough here because there is one ball and
everything competing with it is noise, unlike players crossing (FR-5). A path
unseen for longer than ``ball.max_gap_seconds`` is closed; a gap is never
filled. An unmatched candidate starts a new path.

A path is kept when it holds at least ``ball.min_track_points`` points and its
points span at least ``ball.min_track_travel_pixels``: a static object found
frame after frame makes a long path that goes nowhere.

The frame's ball position is the point of the longest kept path holding that
frame, ties going to the larger summed confidence. Coverage is the share of
frames with a position; it is reported, and nothing acts on it.

What it deliberately does not do
--------------------------------
It finds no touch: the set contact is read off these paths by a later stage. It
does not join paths across a gap, so a path can break at a touch, where the ball
reverses (rotation_5's set). It gives no height and no court position.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Protocol, Sequence

from src.dataset.schema import Dataset, Point, Rect

CONFIG_KEY_MIN_CONFIDENCE = "ball.min_confidence"
CONFIG_KEY_MAX_SPEED = "ball.max_speed_pixels_per_second"
CONFIG_KEY_MAX_GAP = "ball.max_gap_seconds"
CONFIG_KEY_MIN_POINTS = "ball.min_track_points"
CONFIG_KEY_MIN_TRAVEL = "ball.min_track_travel_pixels"


class BallError(Exception):
    """Raised when the stage is wired wrongly, never because no ball was found."""


class ConfigLike(Protocol):
    """The only part of the config object this stage uses."""

    def get(self, key: str) -> Any:
        """Return the value for a dotted config key."""
        ...


class BallFinder(Protocol):
    """A ball detector, as this stage needs it."""

    def balls(self, image: Any) -> Sequence[tuple[Rect, float]]:
        """Return every ball found in one image, as a box and a confidence."""
        ...


@dataclass(frozen=True)
class BallCandidate:
    """One ball box in one frame: its centre in image pixels and its confidence."""

    frame_index: int
    position: Point
    confidence: float


@dataclass(frozen=True)
class BallTrack:
    """One path of the ball: candidates joined frame to frame, gaps left open."""

    track_id: int
    points: tuple[BallCandidate, ...]

    @property
    def first_frame(self) -> int:
        """Return the frame of the path's first point."""
        return self.points[0].frame_index

    @property
    def last_frame(self) -> int:
        """Return the frame of the path's last point."""
        return self.points[-1].frame_index


@dataclass(frozen=True)
class BallResult:
    """The ball's paths through one clip, and where it is in each frame."""

    tracks: tuple[BallTrack, ...]
    positions: dict[int, Point]
    frame_count: int
    candidate_count: int
    dropped_tracks: int
    coverage: float
    notes: tuple[str, ...]

    def position(self, frame_index: int) -> Optional[Point]:
        """Return the ball's image position in one frame, or None."""
        return self.positions.get(frame_index)


class BallTracker:
    """Finds the ball's paths through a rally (FR-3)."""

    def __init__(self, config: ConfigLike) -> None:
        """Read every threshold up front so an unset key fails here, not mid-clip."""
        self._min_confidence = _read_number(config, CONFIG_KEY_MIN_CONFIDENCE, upper=1.0)
        self._max_speed = _read_number(config, CONFIG_KEY_MAX_SPEED)
        self._max_gap = _read_number(config, CONFIG_KEY_MAX_GAP)
        self._min_points = _read_count(config, CONFIG_KEY_MIN_POINTS)
        self._min_travel = _read_number(config, CONFIG_KEY_MIN_TRAVEL)

    @property
    def min_confidence(self) -> float:
        """Return the confidence below which a ball box is not a candidate."""
        return self._min_confidence

    def detect(
        self,
        images: Sequence[Any],
        timestamps: Mapping[int, float],
        frame_indices: Sequence[int],
        finder: BallFinder,
    ) -> BallResult:
        """Find candidates in every image with ``finder``, then join them into paths."""
        if len(images) != len(frame_indices):
            raise BallError(
                f"{len(images)} images were given with {len(frame_indices)} frame "
                f"indices; they must correspond"
            )
        candidates = [
            BallCandidate(
                frame_index=index,
                position=Point(x=box.x + box.width / 2.0, y=box.y + box.height / 2.0),
                confidence=float(confidence),
            )
            for index, image in zip(frame_indices, images)
            for box, confidence in finder.balls(image)
        ]
        return self.track(candidates, timestamps)

    def track(
        self, candidates: Sequence[BallCandidate], timestamps: Mapping[int, float]
    ) -> BallResult:
        """Join candidates into paths and pick each frame's ball position.

        ``timestamps`` maps every frame of the rally to its time in seconds and
        defines the frames, so a frame with no candidate still counts against
        coverage. Candidates under ``ball.min_confidence`` are ignored. Raises
        ``BallError`` only for wiring faults: no frames, or a candidate in a
        frame with no time.
        """
        if not timestamps:
            raise BallError("no frames were given, so there is no rally to follow the ball through")
        for candidate in candidates:
            if candidate.frame_index not in timestamps:
                raise BallError(
                    f"a ball candidate is in frame {candidate.frame_index}, which has no timestamp"
                )
        by_frame: dict[int, list[BallCandidate]] = {}
        for candidate in candidates:
            if candidate.confidence >= self._min_confidence:
                by_frame.setdefault(candidate.frame_index, []).append(candidate)

        live: list[list[BallCandidate]] = []
        finished: list[list[BallCandidate]] = []
        for index in sorted(timestamps):
            time = timestamps[index]
            still = []
            for path in live:
                if time - timestamps[path[-1].frame_index] > self._max_gap:
                    finished.append(path)
                else:
                    still.append(path)
            live = still
            found = by_frame.get(index, [])
            pairs = sorted(
                (
                    _distance(path[-1].position, candidate.position)
                    / (time - timestamps[path[-1].frame_index]),
                    row,
                    column,
                )
                for row, path in enumerate(live)
                for column, candidate in enumerate(found)
                if time > timestamps[path[-1].frame_index]
            )
            taken_paths: set[int] = set()
            taken_candidates: set[int] = set()
            for speed, row, column in pairs:
                if speed > self._max_speed or row in taken_paths or column in taken_candidates:
                    continue
                live[row].append(found[column])
                taken_paths.add(row)
                taken_candidates.add(column)
            for column, candidate in enumerate(found):
                if column not in taken_candidates:
                    live.append([candidate])
        finished.extend(live)

        kept = [path for path in finished if self._keeps(path)]
        kept.sort(key=lambda path: (path[0].frame_index, path[0].position.x, path[0].position.y))
        tracks = tuple(
            BallTrack(track_id=number, points=tuple(path))
            for number, path in enumerate(kept, start=1)
        )
        positions: dict[int, Point] = {}
        owner: dict[int, tuple[int, float]] = {}
        for track in tracks:
            rank = (len(track.points), sum(point.confidence for point in track.points))
            for point in track.points:
                if point.frame_index not in owner or rank > owner[point.frame_index]:
                    owner[point.frame_index] = rank
                    positions[point.frame_index] = point.position
        coverage = len(positions) / len(timestamps)
        dropped = len(finished) - len(kept)
        notes = (
            f"{len(tracks)} ball path(s) kept over {len(timestamps)} frames from "
            f"{sum(len(found) for found in by_frame.values())} candidates; the ball "
            f"is placed in {len(positions)} frames ({coverage:.0%})",
            f"{dropped} path(s) dropped: fewer than {self._min_points} points, or "
            f"spanning under {self._min_travel:g} px, which a static object found "
            f"frame after frame does",
        )
        return BallResult(
            tracks=tracks,
            positions=positions,
            frame_count=len(timestamps),
            candidate_count=sum(len(found) for found in by_frame.values()),
            dropped_tracks=dropped,
            coverage=coverage,
            notes=notes,
        )

    def _keeps(self, path: Sequence[BallCandidate]) -> bool:
        """Return whether a path is long enough and goes somewhere."""
        if len(path) < self._min_points:
            return False
        span = max(
            _distance(a.position, b.position)
            for number, a in enumerate(path)
            for b in path[number + 1 :]
        )
        return span >= self._min_travel


def apply_ball(dataset: Dataset, result: BallResult) -> Dataset:
    """Return a copy of the dataset with each frame's ball position set.

    In image pixels. A frame the result places no ball in gets None, so a
    position from an earlier run is never left behind.
    """
    frames = [
        dataclasses.replace(frame, ball_position=result.position(frame.index))
        for frame in dataset.frames
    ]
    return dataclasses.replace(dataset, frames=frames)


def _distance(a: Point, b: Point) -> float:
    """Return the distance between two image points in pixels."""
    return math.hypot(a.x - b.x, a.y - b.y)


def _read_number(config: ConfigLike, key: str, upper: Optional[float] = None) -> float:
    """Read one positive, finite number, at most ``upper`` when given."""
    try:
        value = config.get(key)
    except Exception as error:
        raise BallError(f"{key} is not available: {error}") from error
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise BallError(f"{key} must be a number, got {value!r}")
    if not math.isfinite(value) or value <= 0 or (upper is not None and value > upper):
        bound = "" if upper is None else f" and at most {upper:g}"
        raise BallError(f"{key} must be a positive number{bound}, got {value!r}")
    return float(value)


def _read_count(config: ConfigLike, key: str) -> int:
    """Read one whole number of at least 2: one point is not a path."""
    try:
        value = config.get(key)
    except Exception as error:
        raise BallError(f"{key} is not available: {error}") from error
    if isinstance(value, bool) or not isinstance(value, int):
        raise BallError(f"{key} must be a whole number, got {value!r}")
    if value < 2:
        raise BallError(f"{key} must be at least 2, got {value!r}")
    return value
