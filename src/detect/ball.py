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

A candidate at a player's feet is dropped first. YOLO's ball class at this
confidence finds shoes, and bright ones often: USA - Bulgaria's neon
yellow-green shoes put a median 24% of a clip's ball positions at someone's
feet (USA - Brazil 7%), the path then turns at the floor and FR-30 finds no
setter contact where the setter plainly sets. Given the frame's person boxes,
a candidate is dropped when, of the boxes holding its centre, the one reaching
lowest in the image, the body in front, holds it within
``ball.feet_band_box_heights`` of its bottom. Only the body in front: at the
set the ball above the setter's head sits at the feet of a far player standing
behind him (rally_0180 of USA - Bulgaria), and is at the setter's hands.

A shoe can still get into a path: just below the bottom of a box, which the
box does not hold, or where the body in front is not the shoe's owner. Where
the ball and a shoe cannot be told apart, the higher is the ball (the
developer, 2026-12-16). So, given the person boxes, for each pair of kept paths
whose frames overlap, the lower one, by the median row of its points in the
overlap, loses each run of consecutive frames reaching into the overlap whose
every point lies within ``ball.feet_band_box_heights`` of some box's bottom,
above or below it. The path splits where a run was cut, since the tracker
never joined the pieces on either side directly, and a piece is not checked
against the keep rule again. Equal medians make the later path of the pair
the lower. On USA - Bulgaria's rally_0072 the ball's path took the jumping
setter's shoe 1 px below his box after a gap, at the frames another path
carried the ball above him, and FR-30 missed the set. The cut counts any box,
so a ball at a far player's feet, as above the setter's head on rally_0180,
could be cut if another path ran above it at the same time; over both USA
matches the rule changed only rally_0072.
Only a run at someone's feet is cut: on USA - Brazil's rally_0028 YOLO puts two
boxes on the ball at the set and the two paths run side by side for thirty
frames, and cutting the lower of them whatever it held lost that set.

A path is kept when it holds at least ``ball.min_track_points`` points and its
points span at least ``ball.min_track_travel_pixels``: a static object found
frame after frame makes a long path that goes nowhere.

The frame's ball position is the point of the kept path with the most points
holding that frame, ties going to the larger summed confidence, then to the
path starting first, then to the one whose first point lies further left, then
higher. A frame between the first and last point of a better path that has no
point there gets no position at all, even when a lesser path has one: the
gap is the ball unseen, and filling it from another path joins two things into
one flight. Found 2026-12-16 on USA - Bulgaria's rally_0152, where a shoe
path's point at floor level (562, 467) in frame 211 sat between the ball at
(825, 112) and (830, 136), so the set's lowest point was not the lowest and
FR-30 read no setter contact. A lesser path still places the frames outside
every better path's span, so the two can meet at a span's end; that splice is
accepted, since outside the span nothing says which is the ball. Coverage is the share of frames with a position;
it is reported, and nothing acts on it.

What it deliberately does not do
--------------------------------
It does not find the person boxes: the composition root passes the ones at
FR-2's ``detector.confidence``. Without them no candidate is dropped at the feet.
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
CONFIG_KEY_FEET_BAND = "ball.feet_band_box_heights"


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

    def people_and_balls(
        self, image: Any
    ) -> tuple[Sequence[tuple[Rect, float]], Sequence[tuple[Rect, float]]]:
        """Return the people and the balls in one image, each a box and a confidence."""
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
    feet_dropped: int = 0
    shoe_cut: int = 0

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
        self._feet_band = _read_number(config, CONFIG_KEY_FEET_BAND, upper=1.0)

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
        person_confidence: Optional[float] = None,
    ) -> BallResult:
        """Find candidates in every image with ``finder``, then join them into paths.

        With ``person_confidence``, the people found at or above it in the same
        model call are the person boxes candidates at the feet are dropped by;
        without it no person is looked for and none is dropped.
        """
        if len(images) != len(frame_indices):
            raise BallError(
                f"{len(images)} images were given with {len(frame_indices)} frame "
                f"indices; they must correspond"
            )
        candidates: list[BallCandidate] = []
        people: Optional[dict[int, list[Rect]]] = None if person_confidence is None else {}
        for index, image in zip(frame_indices, images):
            if people is None:
                found = finder.balls(image)
            else:
                persons, found = finder.people_and_balls(image)
                people[index] = [box for box, score in persons if score >= person_confidence]
            candidates.extend(
                BallCandidate(
                    frame_index=index,
                    position=Point(x=box.x + box.width / 2.0, y=box.y + box.height / 2.0),
                    confidence=float(confidence),
                )
                for box, confidence in found
            )
        return self.track(candidates, timestamps, people)

    def track(
        self,
        candidates: Sequence[BallCandidate],
        timestamps: Mapping[int, float],
        people: Optional[Mapping[int, Sequence[Rect]]] = None,
    ) -> BallResult:
        """Join candidates into paths and pick each frame's ball position.

        ``timestamps`` maps every frame of the rally to its time in seconds and
        defines the frames, so a frame with no candidate still counts against
        coverage. Candidates under ``ball.min_confidence`` are ignored, and,
        when ``people`` maps frames to person boxes, so are candidates at the
        feet of the body in front (see the module docstring). Raises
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
        feet_dropped = 0
        for candidate in candidates:
            if candidate.confidence < self._min_confidence:
                continue
            if people is not None and self._at_feet(
                candidate.position, people.get(candidate.frame_index, ())
            ):
                feet_dropped += 1
                continue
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
        kept.sort(key=_start)
        dropped = len(finished) - len(kept)
        shoe_cut = 0
        if people is not None:
            before = sum(len(path) for path in kept)
            kept = self._cut_shoes(kept, people)
            shoe_cut = before - sum(len(path) for path in kept)
        tracks = tuple(
            BallTrack(track_id=number, points=tuple(path))
            for number, path in enumerate(kept, start=1)
        )
        # Longest first; the sort is stable, so equal paths keep the earlier
        # one's precedence. A gap inside a better path's span stays a gap.
        ranked = sorted(
            tracks,
            key=lambda track: (len(track.points), sum(point.confidence for point in track.points)),
            reverse=True,
        )
        positions: dict[int, Point] = {}
        spans: list[tuple[int, int]] = []
        for track in ranked:
            for point in track.points:
                # A frame placed already lies in its own path's span, so this
                # also stops a lesser path overwriting a better one.
                if any(first <= point.frame_index <= last for first, last in spans):
                    continue
                positions[point.frame_index] = point.position
            spans.append((track.first_frame, track.last_frame))
        coverage = len(positions) / len(timestamps)
        notes = (
            f"{len(tracks)} ball path(s) kept over {len(timestamps)} frames from "
            f"{sum(len(found) for found in by_frame.values())} candidates; the ball "
            f"is placed in {len(positions)} frames ({coverage:.0%})",
            f"{dropped} path(s) dropped: fewer than {self._min_points} points, or "
            f"spanning under {self._min_travel:g} px, which a static object found "
            f"frame after frame does",
        )
        if people is not None:
            notes += (
                f"{feet_dropped} candidate(s) dropped within {self._feet_band:g} box "
                f"heights of the bottom of the body in front: a shoe, not the ball",
                f"{shoe_cut} point(s) cut from paths below another path at the same "
                f"time, every point of their run at someone's feet: a shoe, not the ball",
            )
        return BallResult(
            tracks=tracks,
            positions=positions,
            frame_count=len(timestamps),
            candidate_count=sum(len(found) for found in by_frame.values()),
            dropped_tracks=dropped,
            coverage=coverage,
            notes=notes,
            feet_dropped=feet_dropped,
            shoe_cut=shoe_cut,
        )

    def _at_feet(self, position: Point, boxes: Sequence[Rect]) -> bool:
        """Return whether a point lies at the feet of the body in front of it.

        The body in front is the box holding the point that reaches lowest in
        the image; a far player's feet behind the setter's head do not count.
        Of two reaching equally low, the taller is in front: the nearer of two
        players standing on one image row looks taller.
        """
        holding = [
            box
            for box in boxes
            if box.x <= position.x <= box.x + box.width
            and box.y <= position.y <= box.y + box.height
        ]
        if not holding:
            return False
        front = max(holding, key=lambda box: (box.y + box.height, box.height))
        return front.y + front.height - position.y <= self._feet_band * front.height

    def _cut_shoes(
        self,
        paths: list[list[BallCandidate]],
        people: Mapping[int, Sequence[Rect]],
    ) -> list[list[BallCandidate]]:
        """Return the paths with every shoe run below another path cut out.

        For each pair of paths whose frames overlap, the lower is the one whose
        points in the overlap have the larger median row (the upper of the two
        middle rows for an even count); on a tie, the later of the pair, paths
        being kept in order of first frame, then x, then y. Each of its runs of consecutive frames reaching into the
        overlap is cut when every point of the run is at someone's feet, and
        the path splits where a run was cut, so no path joins points the
        tracker never joined. After a cut every pair is compared again.
        """
        paths = [list(path) for path in paths]
        changed = True
        while changed:
            changed = False
            for one in range(len(paths)):
                for other in range(one + 1, len(paths)):
                    pieces = self._cut_lower(paths, one, other, people)
                    if pieces is not None:
                        lower, kept = pieces
                        paths[lower : lower + 1] = kept
                        paths.sort(key=_start)
                        changed = True
                        break
                if changed:
                    break
        return paths

    def _cut_lower(
        self,
        paths: list[list[BallCandidate]],
        one: int,
        other: int,
        people: Mapping[int, Sequence[Rect]],
    ) -> Optional[tuple[int, list[list[BallCandidate]]]]:
        """Return the lower path of a pair and its pieces after its shoe runs are cut, or None when nothing is cut."""
        a, b = paths[one], paths[other]
        first = max(a[0].frame_index, b[0].frame_index)
        last = min(a[-1].frame_index, b[-1].frame_index)
        rows_a = [p.position.y for p in a if first <= p.frame_index <= last]
        rows_b = [p.position.y for p in b if first <= p.frame_index <= last]
        if not rows_a or not rows_b:
            return None
        lower = one if _upper_median(rows_a) > _upper_median(rows_b) else other
        pieces: list[list[BallCandidate]] = [[]]
        cut = False
        for run in _runs(paths[lower]):
            reaches = run[-1].frame_index >= first and run[0].frame_index <= last
            if reaches and all(
                self._at_any_feet(p.position, people.get(p.frame_index, ())) for p in run
            ):
                cut = True
                if pieces[-1]:
                    pieces.append([])
                continue
            pieces[-1].extend(run)
        if not cut:
            return None
        return lower, [piece for piece in pieces if piece]

    def _at_any_feet(self, position: Point, boxes: Sequence[Rect]) -> bool:
        """Return whether a point is within the feet band of any box's bottom, above or below it."""
        return any(
            box.x <= position.x <= box.x + box.width
            and abs(box.y + box.height - position.y) <= self._feet_band * box.height
            for box in boxes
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


def _start(path: Sequence[BallCandidate]) -> tuple[int, float, float]:
    """Return a path's order: its first frame, then its first point's x, then y."""
    return (path[0].frame_index, path[0].position.x, path[0].position.y)


def _runs(path: Sequence[BallCandidate]) -> list[list[BallCandidate]]:
    """Split a path into runs of consecutive frames."""
    runs = [[path[0]]]
    for previous, point in zip(path, path[1:]):
        if point.frame_index - previous.frame_index > 1:
            runs.append([])
        runs[-1].append(point)
    return runs


def _upper_median(values: Sequence[float]) -> float:
    """Return the median, the upper of the two middle values for an even count."""
    return sorted(values)[len(values) // 2]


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
