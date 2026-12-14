"""
Rotation classification (FR-9).

Assigns each track on the analysed side to a rotation slot 1-6. It does not
name the setter: that is FR-10. The rotation's identity in 5-1 is the setter's
slot, so a stage doing both would be circular — this stage recovers the
arrangement, SetterIdentifier picks one of the six.

Every court dimension, slot layout and rotation rule comes from CourtModel
(NFR-R5). Every threshold comes from the config object (NFR-R4). The config
object is duck-typed on ``get(key)`` so that this module imports no other
stage and the tests need no config loader (NFR-R6, NFR-R8).

Stage C: the serve-receive window
---------------------------------
The overlap rule applies at serve contact, and the receiving formation is held
until then. So rather than finding contact from the ball, the stage takes the
earliest window of ``rotation.reference_window_frames`` frames in which exactly
six analysed tracks are present and every one of them is still: slower than
``rotation.max_stationary_speed_metres_per_second``. A track's speed in a window
is the distance between the median positions of its first and second half of
observations, over the time between their median timestamps, so one bad frame
cannot make a still player look as if he moved.

Each track's reference position is its per-axis median over that window.

Measured on rally_0001, 30-frame windows: from frame 0 to 60 the six near tracks
move at most 0.38 m/s; the pass begins at frame 65-70, when the fastest reaches
0.63 m/s. A window anchored at the clip start would be wrong on a clip that
starts while players are still walking into formation.

Stage D: slots from the overlap rule
------------------------------------
The rule is pairwise, not a ranking: each front-row player is nearer the net
than the back-row player behind him (4 than 5, 3 than 6, 2 than 1), and within
each row the players stand in slot order from the team's left. At serve receive
a front-row outside hitter stands deep to pass, so splitting the rows by rank
puts players in the wrong row with nothing failing.

So all 720 assignments of six tracks to six slots are scored. An assignment's
score is its smallest margin over those seven constraints, each divided by its
threshold: ``rotation.min_row_margin`` for depth, ``rotation.min_slot_margin``
for lateral order. A negative score breaks the rule. The best assignment wins.

The rule cannot reject a formation. Any six positions admit a legal labelling:
sort them across the court into three columns of two and put the deeper of each
pair in the back row, and every margin is at least zero. So the best score is
never negative, and six still tracks that are not a formation at all still come
back resolved; only a low score says so.

The overlap rule does not always pin a formation down. On rally_0001 two
labellings are legal: two players stand 4 cm apart in depth and can swap
between slots 3 and 5. So the runner-up is reported with the slots on which the
two disagree, and confidence is the smaller of the best score and its lead over
the runner-up, each clipped to [0, 1]. One ambiguous pair caps the result. The
runner-up usually breaks the rule (scores below zero), and then the lead is
larger than the best score and the best score is the confidence.

Six players or nothing: with five tracks there is no way to know which slot is
vacant, so a partial assignment would hand FR-10 a lineup that cannot exist.
That reports ``is_resolved=False`` with a note rather than raising. A missing
analysed team does raise — that is pipeline wiring, not bad footage.
"""

from __future__ import annotations

import dataclasses
import itertools
import math
from dataclasses import dataclass, field
from statistics import median
from typing import Any, Optional, Protocol, Sequence

from src.courtmodel.model import CourtModel
from src.dataset.schema import CourtSide, Dataset, Player, PlayerRole, Point

CONFIG_KEY_REFERENCE_WINDOW = "rotation.reference_window_frames"
CONFIG_KEY_MIN_TRACK_OBSERVATIONS = "rotation.min_track_observations"
CONFIG_KEY_MIN_ROW_MARGIN = "rotation.min_row_margin"
CONFIG_KEY_MIN_SLOT_MARGIN = "rotation.min_slot_margin"
CONFIG_KEY_MAX_STATIONARY_SPEED = "rotation.max_stationary_speed_metres_per_second"

# One full margin, in the normalised units every score is in. Not a threshold:
# a runner-up whose lead is under it is close enough to note, and close enough
# that apply_slots writes the slots it disputes as unknown. One name, so the
# note and the dataset cannot disagree.
FULL_MARGIN = 1.0


class RotationError(Exception):
    """Raised when the stage cannot run at all, not when it cannot decide."""


class ConfigLike(Protocol):
    """The only part of the config object this stage uses."""

    def get(self, key: str) -> Any:
        """Return the value for a dotted config key."""
        ...


@dataclass(frozen=True)
class RotationResult:
    """The slot assignment for one clip.

    ``slots`` maps track id to rotation slot 1-6. It is empty when the
    assignment is unresolved. ``window`` is the first and last frame index of
    the serve-receive window the positions were taken over. ``runner_up`` is
    the second-best assignment and ``score`` / ``runner_up_score`` their
    normalised worst margins; a negative score breaks the overlap rule.
    ``confidence`` is 0.0 when unresolved, and otherwise the smaller of the best
    score and its lead over the runner-up, each clipped to [0, 1].
    """

    side: Optional[CourtSide]
    slots: dict[int, int]
    confidence: float
    is_resolved: bool
    notes: tuple[str, ...] = ()
    window: Optional[tuple[int, int]] = None
    score: float = 0.0
    runner_up: dict[int, int] = field(default_factory=dict)
    runner_up_score: float = 0.0

    def slot_of(self, track_id: int) -> Optional[int]:
        """Return the slot held by one track, or None if it has none."""
        return self.slots.get(track_id)

    def track_in_slot(self, slot: int) -> Optional[int]:
        """Return the track holding one slot, or None if the slot is vacant."""
        for track_id, held in self.slots.items():
            if held == slot:
                return track_id
        return None

    def assigned_tracks(self) -> tuple[int, ...]:
        """Return the assigned track ids ordered by the slot they hold."""
        return tuple(
            track_id
            for track_id, _ in sorted(self.slots.items(), key=lambda item: item[1])
        )

    def disputed_slots(self) -> tuple[int, ...]:
        """Return the slots a close runner-up fills differently from the best.

        Close means its lead is under ``FULL_MARGIN``, where ``classify`` notes
        it. A runner-up further behind disputes nothing: there always is one,
        and it usually differs on most slots. ``runner_up`` itself is kept
        whole either way.
        """
        if not self.runner_up or self.score - self.runner_up_score >= FULL_MARGIN:
            return ()
        return tuple(
            sorted(
                slot
                for track_id, slot in self.slots.items()
                if self.runner_up.get(track_id) != slot
            )
        )


@dataclass(frozen=True)
class ServeReceiveWindow:
    """The serve-receive window: its frames, each track's median position, and
    the fastest track's speed in metres per second."""

    first: int
    last: int
    positions: dict[int, Point]
    fastest: float


def _unresolved(side: Optional[CourtSide], note: str) -> RotationResult:
    """Return a result reporting that the arrangement could not be recovered."""
    return RotationResult(
        side=side, slots={}, confidence=0.0, is_resolved=False, notes=(note,)
    )


class RotationClassifier:
    """Assigns rotation slots to the tracks on the analysed side (FR-9)."""

    def __init__(self, config: ConfigLike, court: Optional[CourtModel] = None) -> None:
        """Read every threshold up front so an unset key fails here, not mid-clip."""
        self._court = CourtModel() if court is None else court
        self._reference_window = self._read_count(config, CONFIG_KEY_REFERENCE_WINDOW)
        self._min_track_observations = self._read_count(
            config, CONFIG_KEY_MIN_TRACK_OBSERVATIONS
        )
        self._min_row_margin = self._read_number(config, CONFIG_KEY_MIN_ROW_MARGIN)
        self._min_slot_margin = self._read_number(config, CONFIG_KEY_MIN_SLOT_MARGIN)
        self._max_stationary_speed = self._read_number(config, CONFIG_KEY_MAX_STATIONARY_SPEED)

    @property
    def court(self) -> CourtModel:
        """Return the court model this classifier reads geometry from."""
        return self._court

    # -- Public API -----------------------------------------------------------

    def classify(self, dataset: Dataset) -> RotationResult:
        """Return the slot assignment for the analysed side of one clip."""
        team = dataset.analysed_team()
        if team is None:
            raise RotationError(
                "dataset has no team marked as analysed; team separation "
                "must run before rotation classification"
            )
        side = team.side

        track_ids = [
            player.track_id for player in dataset.players if player.team is side
        ]
        rows = self._court.slot_grid()
        required = sum(len(row) for row in rows)

        if len(track_ids) < required:
            return _unresolved(
                side,
                f"{len(track_ids)} tracks on the {side.value} side, "
                f"at least {required} are needed",
            )

        window = self.serve_receive_window(dataset, track_ids)
        if window is None:
            return _unresolved(side, self._no_window_note(dataset, track_ids, required))

        return self._assign(side, window, rows)

    def serve_receive_window(
        self, dataset: Dataset, track_ids: Sequence[int]
    ) -> Optional[ServeReceiveWindow]:
        """Return the earliest window holding exactly six still tracks, or None.

        A track is present in a window when it has at least
        ``rotation.min_track_observations`` observations inside it. A present
        track needs two observations to show that it is still; one is not
        evidence either way, so the window is not taken.
        """
        times = {frame.index: frame.timestamp for frame in dataset.frames}
        if not times:
            return None
        required = sum(len(row) for row in self._court.slot_grid())
        observations = {
            track_id: [
                observation
                for observation in dataset.observations_for_track(track_id)
                if observation.frame_index in times
            ]
            for track_id in track_ids
        }
        last_frame = max(times)
        for first in sorted(times):
            last = first + self._reference_window - 1
            if last > last_frame:
                break
            present = {}
            for track_id, track in observations.items():
                inside = [o for o in track if first <= o.frame_index <= last]
                if len(inside) >= self._min_track_observations:
                    present[track_id] = inside
            if len(present) != required:
                continue
            speeds = [self._speed(inside, times) for inside in present.values()]
            if any(speed is None or speed > self._max_stationary_speed for speed in speeds):
                continue
            return ServeReceiveWindow(
                first=first,
                last=last,
                positions={
                    track_id: _median_point([o.court_position for o in inside])
                    for track_id, inside in present.items()
                },
                fastest=max(speed for speed in speeds if speed is not None),
            )
        return None

    # -- Internals ------------------------------------------------------------

    @staticmethod
    def _speed(observations: Sequence[Any], times: dict[int, float]) -> Optional[float]:
        """Return a track's speed across a window in metres per second.

        The distance between the median positions of the first and second half
        of its observations, over the time between their median timestamps.
        None when there are too few observations to have two halves.
        """
        ordered = sorted(observations, key=lambda observation: observation.frame_index)
        half = len(ordered) // 2
        if half == 0:
            return None
        early, late = ordered[:half], ordered[half:]
        elapsed = median(times[o.frame_index] for o in late) - median(
            times[o.frame_index] for o in early
        )
        if elapsed <= 0.0:
            return None
        start = _median_point([o.court_position for o in early])
        end = _median_point([o.court_position for o in late])
        return math.hypot(end.x - start.x, end.y - start.y) / elapsed

    def _no_window_note(
        self, dataset: Dataset, track_ids: Sequence[int], required: int
    ) -> str:
        """Explain why no serve-receive window was found."""
        return (
            f"no window of {self._reference_window} frames holds exactly "
            f"{required} of the {len(track_ids)} analysed tracks, each with at "
            f"least {self._min_track_observations} observation(s) and all slower "
            f"than {self._max_stationary_speed:g} m/s"
        )

    def _assign(
        self,
        side: CourtSide,
        window: ServeReceiveWindow,
        rows: tuple[tuple[int, ...], ...],
    ) -> RotationResult:
        """Score every assignment against the overlap rule and keep the best two."""
        track_ids = sorted(window.positions)
        slots = [slot for row in rows for slot in row]
        scored = []
        for permutation in itertools.permutations(slots):
            assignment = dict(zip(track_ids, permutation))
            scored.append((self._score(assignment, window.positions, side, rows), assignment))
        scored.sort(key=lambda item: -item[0])
        (best, assigned), (second, runner_up) = scored[0], scored[1]

        confidence = min(_clip(best), _clip(best - second))
        notes = [
            f"serve-receive window frames {window.first}-{window.last}, fastest "
            f"track {window.fastest:.2f} m/s"
        ]
        if best < FULL_MARGIN:
            notes.append(
                f"the best assignment's tightest constraint is {best:.2f} of its "
                f"margin"
            )
        disputed = sorted(
            slot for track_id, slot in assigned.items() if runner_up[track_id] != slot
        )
        if best - second < FULL_MARGIN:
            notes.append(
                f"the runner-up assignment scores {second:.2f} against {best:.2f} "
                f"and fills slots {disputed} differently"
            )

        return RotationResult(
            side=side,
            slots=assigned,
            confidence=confidence,
            is_resolved=True,
            notes=tuple(notes),
            window=(window.first, window.last),
            score=best,
            runner_up=runner_up,
            runner_up_score=second,
        )

    def _score(
        self,
        assignment: dict[int, int],
        positions: dict[int, Point],
        side: CourtSide,
        rows: tuple[tuple[int, ...], ...],
    ) -> float:
        """Return an assignment's smallest normalised overlap-rule margin."""
        at = {slot: positions[track_id] for track_id, slot in assignment.items()}
        front, back = rows
        margins = [
            (self._court.distance_to_net(at[behind]) - self._court.distance_to_net(at[ahead]))
            / self._min_row_margin
            for ahead, behind in zip(front, back)
        ]
        for row in rows:
            for left, right in zip(row, row[1:]):
                margins.append(
                    (self._team_left_key(at[right], side) - self._team_left_key(at[left], side))
                    / self._min_slot_margin
                )
        return min(margins)

    def _team_left_key(self, position: Point, side: CourtSide) -> float:
        """Return a sort key increasing from the team's own left to its right.

        The handedness is read out of CourtModel rather than restated here:
        the camera sits behind the near half, so the far half is mirrored, and
        only CourtModel knows which way (NFR-R5).
        """
        front_row = self._court.slot_grid()[0]
        leftmost = self._court.nominal_position(front_row[0], side).x
        rightmost = self._court.nominal_position(front_row[-1], side).x
        sign = 1.0 if leftmost <= rightmost else -1.0
        return sign * position.x


    @staticmethod
    def _read_number(config: ConfigLike, key: str) -> float:
        """Read one positive, finite number, turning any failure into this stage's error."""
        try:
            value = config.get(key)
        except Exception as error:
            raise RotationError(f"{key} is not available: {error}") from error
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise RotationError(f"{key} must be a number, got {value!r}")
        if not math.isfinite(value) or value <= 0:
            raise RotationError(f"{key} must be a positive number, got {value!r}")
        return float(value)

    @staticmethod
    def _read_count(config: ConfigLike, key: str) -> int:
        """Read one whole number of at least 1."""
        try:
            value = config.get(key)
        except Exception as error:
            raise RotationError(f"{key} is not available: {error}") from error
        if isinstance(value, bool) or not isinstance(value, int):
            raise RotationError(f"{key} must be a whole number, got {value!r}")
        if value < 1:
            raise RotationError(f"{key} must be at least 1, got {value!r}")
        return value


def apply_slots(dataset: Dataset, result: RotationResult) -> Dataset:
    """Return a copy of the dataset with the result's slots written to its players.

    Only the analysed side's players change. When the runner-up comes within
    one full margin of the best — the point at which ``classify`` notes it — a
    track in a slot it fills differently gets no slot and role UNKNOWN: the
    dataset has nowhere to put a runner-up, and a coin-flip slot written as a
    fact would become a coin-flip role in FR-10. UNKNOWN on a slotless track is
    what tells FR-10 which tracks dispute the empty slots. A runner-up further
    behind disputes nothing: there always is one, and it usually differs on
    most slots. Not "legal", either: a labelling at exactly zero margin is
    legal, and the serve-receive fixture's runner-ups all are.

    The libero keeps its role. Every other analysed track loses any slot and
    role it had: roles are FR-10's and follow from these slots, so new slots
    make them stale, and a rerun cannot leave a stale SETTER behind.
    """
    disputed_slots = set(result.disputed_slots())
    players = []
    for player in dataset.players:
        if result.side is None or player.team is not result.side:
            players.append(player)
            continue
        slot = result.slots.get(player.track_id)
        is_libero = player.role is PlayerRole.LIBERO
        if slot is not None and slot in disputed_slots:
            role = PlayerRole.LIBERO if is_libero else PlayerRole.UNKNOWN
            players.append(dataclasses.replace(player, slot=None, role=role))
        else:
            role = PlayerRole.LIBERO if is_libero else None
            players.append(dataclasses.replace(player, slot=slot, role=role))
    return dataclasses.replace(dataset, players=players)


def _median_point(points: Sequence[Point]) -> Point:
    """Return the per-axis median of some points."""
    return Point(
        x=float(median(point.x for point in points)),
        y=float(median(point.y for point in points)),
    )


def _clip(value: float) -> float:
    """Return a value clipped to [0, 1]."""
    return min(1.0, max(0.0, value))
