"""
Setter identification and roles (FR-10, section 13 stages E and F).

Reads a dataset whose analysed players carry FR-9's slots and FR-8's libero,
names the setter, and derives all six roles. The rotation is then the setter's
slot, which ``Dataset.rotation()`` reads back from the roles; nothing stores it.

Every court dimension and rotation rule comes from CourtModel (NFR-R5): the
setting zone, the lineup order, the libero rule and the candidate rotations.
Every threshold comes from the config object (NFR-R4), duck-typed on
``get(key)`` so this module imports no other stage (NFR-R6).

Stage E: two candidates, then movement
--------------------------------------
The libero replaces the back-row middle, so its slot narrows the rotation to
two candidates three slots apart: one a front-row setter, one a back-row setter.
Nothing about an arrangement says which (section 6), so movement decides.

A candidate's distance to the setting zone is taken from two per-axis median
positions, before and after, and its fall is the first minus the second. One
wild frame moves neither median. The window's first frame is the earliest in
which every slotted and disputed track is observed: the formation.

- With ``Dataset.serve_contact`` set (FR-29), before is every observation from
  the formation's first frame up to and including contact, and after is every
  observation in the ``setter.convergence_window_seconds`` after it. A back-row
  setter starts running at the serve, so this is where the run is.
- Without it — FR-29 has not run, or found no jump — the window runs
  ``setter.convergence_window_seconds`` from the formation's first frame and
  each candidate's observations in it are split into halves. On rally_0001
  that window ends before the serve, so a note says which anchor was used.

A formation first complete only after contact reports unresolved: there is no
"before" to measure from. A candidate seen before contact and never after has
no fall, and an empty slot has none if any one of its disputed tracks is lost,
since the slot stands for all of them at their worst. The falls are then
not compared, and only the setting position can decide. FR-5 ends the
formation's back-row tracks around the serve on rally_0001, so this is the
common case there, and it is blind to one thing: a back-row setter whose run
was lost, while a front-row player stands at the setting position.

So when the setting position decides with a serve contact, every other track
of the analysed side is checked, whatever its id: one that starts behind the
attack line after contact and closes on the net by more than
``setter.min_runner_close_metres`` vetoes the answer, which reports unresolved
naming it. It never names anyone, so convergence still only chooses between the
libero's two candidates. On rally_0001 the largest such fall is 0.22 m (#17).
The runner's close has its own key, apart from ``setter.ambiguity_margin``: one
compares two candidates' falls, the other judges one track's run.

The fall is measured towards the setting zone, not the net. A front-row setter
slides along the net to the setting position, which net distance cannot see
(fixture state 3: 1.72 m towards the zone, -0.11 m towards the net). A setter
chasing an off-target pass moves away from the zone instead; #11 on rally_0001
does, and the setting position names him.

1. A candidate whose fall beats the other's by ``setter.ambiguity_margin`` is
   the setter: the setter travels to the setting position, and ranking by how
   far a player travelled, never by where it ends up, is what defeats the
   player already standing there.
2. Otherwise, if exactly one candidate starts within ``setter.setting_zone_radius``
   of the zone, it is the setter. Nothing converging happens only when the
   setter already stands at the setting position.
3. Otherwise the result is unresolved, with both candidates named.

Convergence is not run over all six players, as section 13 first planned. On
rally_0001 the player whose distance falls most is an outside hitter moving up
to attack, so a second route ranking all six would have disagreed with a correct
answer. A clip with no libero in a slot reports unresolved for the same reason.

FR-9 leaves a slot it cannot pin down empty and marks the tracks disputing it
UNKNOWN. A candidate slot left empty stands for all those tracks at once, at
their worst: the largest fall and the nearest start. The known candidate wins
only if it beats every one of them, and an empty slot never names a setter,
because which track holds it is exactly what is not known.

Stage F: roles
--------------
The setter's slot is the rotation, and ``CourtModel.roles_by_slot`` maps the
fixed lineup order onto the slots from it, LIBERO in the back-row middle's slot.
A disputed track's role stays UNKNOWN.

Confidence is the smallest of its parts. Decided by the fall: how far the gap
cleared the margin, as a fraction of the margin. Decided by the setting
position: how far inside the radius the setter started and how far outside it
the other candidate did, each as a fraction of the radius.

Stages report; only wiring raises. A dataset with no analysed team raises
``SetterError``; everything about the footage reports unresolved with a note.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field
from enum import Enum
from statistics import median
from typing import Any, Optional, Protocol, Sequence

from src.courtmodel.model import CourtModel
from src.dataset.schema import CourtSide, Dataset, Player, PlayerRole, Point

CONFIG_KEY_CONVERGENCE_WINDOW = "setter.convergence_window_seconds"
CONFIG_KEY_SETTING_ZONE_RADIUS = "setter.setting_zone_radius"
CONFIG_KEY_AMBIGUITY_MARGIN = "setter.ambiguity_margin"
CONFIG_KEY_MIN_RUNNER_CLOSE = "setter.min_runner_close_metres"


class SetterError(Exception):
    """Raised when the stage is wired wrongly: bad config, or no analysed team."""


class ConfigLike(Protocol):
    """The only part of the config object this stage uses."""

    def get(self, key: str) -> Any:
        """Return the value stored under a dotted key."""
        ...


class Route(str, Enum):
    """Which rule named the setter."""

    CONVERGENCE = "CONVERGENCE"
    SETTING_POSITION = "SETTING_POSITION"


@dataclass(frozen=True)
class Candidate:
    """One of the two slots the libero leaves possible for the setter.

    ``track_ids`` holds the slot's one track, or every disputed track when FR-9
    left the slot empty. ``start`` and ``fall`` are in metres; for an empty slot
    they are the disputed tracks' worst case, the nearest start and the largest
    fall. ``None`` until measured; ``fall`` stays ``None`` when a track was not
    seen after serve contact.
    """

    slot: int
    track_ids: tuple[int, ...]
    is_disputed: bool
    start: Optional[float] = None
    fall: Optional[float] = None


@dataclass(frozen=True)
class SetterResult:
    """The setter, its slot and every slotted track's role, for one clip."""

    side: Optional[CourtSide]
    is_resolved: bool
    confidence: float
    notes: tuple[str, ...]
    setter_track: Optional[int] = None
    setter_slot: Optional[int] = None
    route: Optional[Route] = None
    candidates: tuple[Candidate, ...] = ()
    roles: dict[int, PlayerRole] = field(default_factory=dict)
    window: Optional[tuple[int, int]] = None

    @property
    def rotation(self) -> Optional[int]:
        """Return the rotation, which in 5-1 is the setter's slot."""
        return self.setter_slot

    def role_of(self, track_id: int) -> Optional[PlayerRole]:
        """Return the role given to a track, or None when it was given none."""
        return self.roles.get(track_id)


@dataclass(frozen=True)
class _Window:
    """The frames a candidate's fall is measured over.

    ``first`` is the formation's first frame. With a serve contact, ``before``
    runs from it to contact and ``after`` past contact; without one, ``before``
    is the whole window and ``after`` is empty.
    """

    first: int
    contact: Optional[int]
    before: frozenset[int]
    after: frozenset[int]

    @property
    def span(self) -> tuple[int, int]:
        """Return the window's first and last frame."""
        return self.first, max(self.before | self.after)


class SetterIdentifier:
    """Names the setter and derives the roles of the analysed side (FR-10)."""

    def __init__(self, config: ConfigLike, court: Optional[CourtModel] = None) -> None:
        """Read every threshold up front so an unset key fails here, not mid-clip."""
        self._court = CourtModel() if court is None else court
        self._window_seconds = _read_number(config, CONFIG_KEY_CONVERGENCE_WINDOW)
        self._radius = _read_number(config, CONFIG_KEY_SETTING_ZONE_RADIUS)
        self._margin = _read_number(config, CONFIG_KEY_AMBIGUITY_MARGIN)
        self._runner_close = _read_number(config, CONFIG_KEY_MIN_RUNNER_CLOSE)

    @property
    def court(self) -> CourtModel:
        """Return the court model this stage reads geometry and rules from."""
        return self._court

    # -- Public API -----------------------------------------------------------

    def identify(self, dataset: Dataset) -> SetterResult:
        """Return the setter and roles for the analysed side of one clip."""
        team = dataset.analysed_team()
        if team is None:
            raise SetterError(
                "dataset has no team marked as analysed; team separation "
                "must run before setter identification"
            )
        side = team.side
        players = [player for player in dataset.players if player.team is side]

        slotted: dict[int, Player] = {}
        slots = {slot for row in self._court.slot_grid() for slot in row}
        for player in players:
            if player.slot is None:
                continue
            if player.slot not in slots:
                return _unresolved(
                    side, f"track {player.track_id} holds slot {player.slot}, not a rotation slot"
                )
            if player.slot in slotted:
                return _unresolved(
                    side,
                    f"tracks {slotted[player.slot].track_id} and {player.track_id} "
                    f"both hold slot {player.slot}",
                )
            slotted[player.slot] = player
        disputed = tuple(
            player.track_id
            for player in players
            if player.slot is None and player.role is PlayerRole.UNKNOWN
        )
        empty = sorted(slots - set(slotted))
        if empty and not disputed:
            return _unresolved(
                side,
                f"no track holds slot(s) {empty}, and FR-9 marked none as disputed",
            )

        liberos = [player for player in slotted.values() if player.role is PlayerRole.LIBERO]
        if len(liberos) != 1:
            return _unresolved(
                side,
                f"{len(liberos)} slotted tracks are the libero, exactly 1 is "
                f"needed to narrow the rotation",
            )
        libero = liberos[0]
        rotations = self._court.candidate_rotations_for_libero_slot(libero.slot)
        if not rotations:
            return _unresolved(
                side,
                f"the libero (track {libero.track_id}) is in slot {libero.slot}, "
                f"a front-row slot, which no rotation allows",
            )

        candidates = []
        for rotation in rotations:
            slot = self._court.setter_slot(rotation)
            if slot in slotted:
                candidates.append(Candidate(slot, (slotted[slot].track_id,), False))
            else:
                candidates.append(Candidate(slot, disputed, True))

        times = {frame.index: frame.timestamp for frame in dataset.frames}
        contact = dataset.serve_contact
        if contact is not None and contact not in times:
            return _unresolved(
                side,
                f"serve contact is frame {contact}, which is not a frame of this dataset",
                candidates=tuple(candidates),
            )
        window = self._window(
            dataset, [p.track_id for p in slotted.values()] + list(disputed), contact
        )
        if window is None:
            return _unresolved(
                side,
                "no frame holds every slotted and disputed track, so the "
                "convergence window has no start",
                candidates=tuple(candidates),
            )
        if window.contact is not None and window.first > window.contact:
            return _unresolved(
                side,
                f"the formation is first complete at frame {window.first}, after "
                f"serve contact at frame {window.contact}, so there is nothing to "
                f"measure a fall from",
                candidates=tuple(candidates),
            )

        zone = self._court.setting_zone_centre(side)
        measured = []
        for candidate in candidates:
            readings = [
                self._measure(dataset, track_id, window, zone)
                for track_id in candidate.track_ids
            ]
            short = [
                track_id
                for track_id, reading in zip(candidate.track_ids, readings)
                if reading is None
            ]
            if short:
                # Only the fallback gets here: anchored, every track is seen at
                # the formation's first frame, which is at or before contact.
                return _unresolved(
                    side,
                    f"track(s) {short} in slot {candidate.slot} have fewer than two "
                    f"observations in the convergence window",
                    candidates=tuple(candidates),
                    window=window.span,
                )
            falls = [fall for _, fall in readings]
            measured.append(
                dataclasses.replace(
                    candidate,
                    start=min(start for start, _ in readings),
                    fall=None if None in falls else max(falls),
                )
            )
        return self._decide(dataset, side, tuple(measured), slotted, disputed, window)

    # -- Internals ------------------------------------------------------------

    def _window(
        self, dataset: Dataset, track_ids: Sequence[int], contact: Optional[int]
    ) -> Optional["_Window"]:
        """Return the convergence window, or None when it has no first frame.

        Its first frame is the earliest in which every given track is observed.
        With a serve contact, ``before`` runs from there up to and including
        contact and ``after`` covers ``setter.convergence_window_seconds`` past
        it. Without one, ``before`` covers the same length of time from the
        first frame and ``after`` is empty: each track's observations in it are
        split into halves instead.
        """
        times = {frame.index: frame.timestamp for frame in dataset.frames}
        seen = None
        for track_id in track_ids:
            frames = {
                observation.frame_index
                for observation in dataset.observations_for_track(track_id)
                if observation.frame_index in times
            }
            seen = frames if seen is None else seen & frames
        if not seen:
            return None
        first = min(seen)
        if contact is None:
            start = times[first]
            before = frozenset(
                index
                for index, timestamp in times.items()
                if start <= timestamp <= start + self._window_seconds
            )
            return _Window(first=first, contact=None, before=before, after=frozenset())
        moment = times[contact]
        before = frozenset(index for index in times if first <= index <= contact)
        after = frozenset(
            index
            for index, timestamp in times.items()
            if moment < timestamp <= moment + self._window_seconds
        )
        return _Window(first=first, contact=contact, before=before, after=after)

    def _runners(
        self,
        dataset: Dataset,
        side: CourtSide,
        window: "_Window",
        named: tuple[int, ...],
    ) -> list[tuple[int, float, float]]:
        """Return every track that ran in from the back row after serve contact.

        The check behind the setting-position route: with a candidate unseen
        after contact, whoever stands at the setting zone is named, and a
        back-row setter whose track FR-5 lost would go unseen. So every track of
        the analysed side seen at least twice in the window after contact is
        looked at, whatever its id, except the tracks about to be named and the
        libero's, who can never be the setter. The losing candidate is looked
        at too: closing from the back row, it is the run this check is for. One
        whose first half's median position is behind the attack line and whose
        distance to the net falls by more than ``setter.min_runner_close_metres``
        between its halves' medians is a runner. It vetoes; it never names.

        Empty without a serve contact, because ``window.after`` is then empty:
        the check is about the run at the serve. Only tracks with a ``Player``
        record are looked at; the dataset writer records one for every track.
        Each runner is (track id, starting distance to the net, fall).
        """
        runners = []
        for player in dataset.players:
            if player.team is not side or player.track_id in named:
                continue
            if player.role is PlayerRole.LIBERO:
                continue
            after = [
                o
                for o in dataset.observations_for_track(player.track_id)
                if o.frame_index in window.after
            ]
            half = len(after) // 2
            if half == 0:
                continue
            early = [o.court_position for o in after[:half]]
            if self._court.is_front_row(_median_point(early)):
                continue
            start = _net_distance(self._court, early)
            fall = start - _net_distance(self._court, [o.court_position for o in after[half:]])
            if fall > self._runner_close:
                runners.append((player.track_id, start, fall))
        return runners

    @staticmethod
    def _measure(
        dataset: Dataset, track_id: int, window: "_Window", zone: Point
    ) -> Optional[tuple[float, Optional[float]]]:
        """Return a track's starting distance to the setting zone and its fall.

        Each distance is from a per-axis median position. With a serve contact,
        before and after contact: None when the track is not seen before it,
        and a fall of None when it is not seen after. Without one, the first
        and second half of its observations in the window: None with fewer
        than two, which have no two halves.
        """
        track = dataset.observations_for_track(track_id)
        if window.contact is None:
            ordered = [o for o in track if o.frame_index in window.before]
            half = len(ordered) // 2
            if half == 0:
                return None
            early, late = ordered[:half], ordered[half:]
        else:
            early = [o for o in track if o.frame_index in window.before]
            late = [o for o in track if o.frame_index in window.after]
            if not early:
                return None
        start = _distance(_median_point([o.court_position for o in early]), zone)
        if not late:
            return start, None
        end = _distance(_median_point([o.court_position for o in late]), zone)
        return start, start - end

    def _decide(
        self,
        dataset: Dataset,
        side: CourtSide,
        candidates: tuple[Candidate, ...],
        slotted: dict[int, Player],
        disputed: tuple[int, ...],
        window: "_Window",
    ) -> SetterResult:
        """Pick the setter between two measured candidates, then derive the roles."""
        first, second = candidates
        if window.contact is None:
            anchor = (
                f"convergence window frames {window.span[0]}-{window.span[1]} from "
                f"the formation's first frame: the dataset has no serve contact"
            )
        else:
            anchor = (
                f"convergence window frames {window.span[0]}-{window.span[1]}, "
                f"split at serve contact, frame {window.contact}"
            )
        notes = [anchor, *(_describe(candidate) for candidate in candidates)]

        unmeasured = [c.slot for c in candidates if c.fall is None]
        gap = 0.0 if unmeasured else first.fall - second.fall
        compared = (
            f"slot(s) {unmeasured} are not seen after serve contact, so the falls "
            f"are not compared"
            if unmeasured
            else f"the falls differ by {abs(gap):.2f} m, under the {self._margin:g} m margin"
        )
        inside = [c for c in candidates if c.start <= self._radius]
        if not unmeasured and abs(gap) >= self._margin:
            winner, loser = (first, second) if gap > 0 else (second, first)
            route = Route.CONVERGENCE
            confidence = _clip(abs(gap) / self._margin - 1.0)
            notes.append(
                f"slot {winner.slot}'s fall beats slot {loser.slot}'s by "
                f"{abs(gap):.2f} m against a margin of {self._margin:g} m"
            )
        elif len(inside) == 1:
            winner = inside[0]
            loser = second if winner is first else first
            route = Route.SETTING_POSITION
            confidence = min(
                _clip(1.0 - winner.start / self._radius),
                _clip(loser.start / self._radius - 1.0),
            )
            notes.append(
                f"{compared}; only slot {winner.slot} starts within {self._radius:g} m "
                f"of the setting zone, so its player was already there"
            )
            runners = self._runners(dataset, side, window, winner.track_ids)
            if runners:
                notes.append(
                    "but someone ran in from the back row after serve contact, who "
                    "may be a back-row setter whose own track was lost: "
                    + "; ".join(
                        f"track {track_id} from {depth:.2f} m off the net, closing "
                        f"{fall:.2f} m"
                        for track_id, depth, fall in runners
                    )
                )
                return _unresolved(side, *notes, candidates=candidates, window=window.span)
        else:
            notes.append(
                f"{compared}, and {len(inside)} candidates start within "
                f"{self._radius:g} m of the setting zone"
            )
            return _unresolved(side, *notes, candidates=candidates, window=window.span)

        if winner.is_disputed:
            notes.append(
                f"the setter is in slot {winner.slot}, which FR-9 left empty: "
                f"tracks {list(winner.track_ids)} dispute it"
            )
            return _unresolved(side, *notes, candidates=candidates, window=window.span)

        roles_by_slot = self._court.roles_by_slot(winner.slot)
        roles = {player.track_id: roles_by_slot[slot] for slot, player in slotted.items()}
        roles.update({track_id: PlayerRole.UNKNOWN for track_id in disputed})
        empty = sorted(set(roles_by_slot) - set(slotted))
        if empty:
            notes.append(
                "slots "
                + ", ".join(f"{slot} ({roles_by_slot[slot].value})" for slot in empty)
                + f" are held by tracks {list(disputed)} in an order FR-9 could not fix"
            )

        return SetterResult(
            side=side,
            is_resolved=True,
            confidence=confidence,
            notes=tuple(notes),
            setter_track=winner.track_ids[0],
            setter_slot=winner.slot,
            route=route,
            candidates=candidates,
            roles=roles,
            window=window.span,
        )


def _net_distance(court: CourtModel, points: Sequence[Point]) -> float:
    """Return the distance to the net of some points' per-axis median."""
    return court.distance_to_net(_median_point(points))


def apply_roles(dataset: Dataset, result: SetterResult) -> Dataset:
    """Return a copy of the dataset with the result's roles written to its players.

    Resolved, every role the result gives is written. Unresolved, every slotted
    track that is not the libero is marked UNKNOWN: the stage ran and could not
    decide, which is not the same as not having run. Tracks with no slot and no
    dispute keep whatever role they had.
    """
    players = []
    for player in dataset.players:
        if result.side is None or player.team is not result.side:
            players.append(player)
        elif player.track_id in result.roles:
            players.append(dataclasses.replace(player, role=result.roles[player.track_id]))
        elif not result.is_resolved and player.slot is not None and player.role is not PlayerRole.LIBERO:
            players.append(dataclasses.replace(player, role=PlayerRole.UNKNOWN))
        else:
            players.append(player)
    return dataclasses.replace(dataset, players=players)


def _unresolved(
    side: Optional[CourtSide],
    *notes: str,
    candidates: tuple[Candidate, ...] = (),
    window: Optional[tuple[int, int]] = None,
) -> SetterResult:
    """Return a result reporting that the setter could not be named."""
    return SetterResult(
        side=side,
        is_resolved=False,
        confidence=0.0,
        notes=tuple(notes),
        candidates=candidates,
        window=window,
    )


def _describe(candidate: Candidate) -> str:
    """Return one line saying where a candidate started and how far it fell."""
    who = (
        f"disputed tracks {list(candidate.track_ids)}, at their nearest and fastest"
        if candidate.is_disputed
        else f"track {candidate.track_ids[0]}"
    )
    fall = (
        "not seen after serve contact"
        if candidate.fall is None
        else f"falls {candidate.fall:.2f} m"
    )
    return f"slot {candidate.slot}, {who}: starts {candidate.start:.2f} m from the setting zone, {fall}"


def _read_number(config: ConfigLike, key: str) -> float:
    """Read one positive, finite number, turning any failure into this stage's error."""
    try:
        value = config.get(key)
    except Exception as error:
        raise SetterError(f"{key} is not available: {error}") from error
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SetterError(f"{key} must be a number, got {value!r}")
    if not math.isfinite(value) or value <= 0:
        raise SetterError(f"{key} must be a positive number, got {value!r}")
    return float(value)


def _median_point(points: Sequence[Point]) -> Point:
    """Return the per-axis median of some points."""
    return Point(
        x=float(median(point.x for point in points)),
        y=float(median(point.y for point in points)),
    )


def _distance(a: Point, b: Point) -> float:
    """Return the distance between two points in metres."""
    return math.hypot(a.x - b.x, a.y - b.y)


def _clip(value: float) -> float:
    """Return a value clipped to [0, 1]."""
    return min(1.0, max(0.0, value))
