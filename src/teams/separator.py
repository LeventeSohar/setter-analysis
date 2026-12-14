"""
Team separation (FR-8).

Takes FR-5's tracks and says, for each one, which team's jersey it wears, and
which of the analysed team's tracks are the libero. Section 13's stage B.

Colour arrives through the data
-------------------------------
Every observation FR-5 writes carries the torso colour the composition root
measured for it, so this stage reads no pixels and has no seam of its own. A
track's colour is the per-axis median of its observations' colours, so readings
taken through an overlapping body do not move it.

The team colours are anchored by court position
-----------------------------------------------
The near colour is the per-axis median of every observation in the tracks whose
median position lies in the near half; the far colour likewise. Pooling the
observations weights each track by how long it was seen, so the six players who
are on court all rally outvote a ball retriever seen for a second. The near team
is the analysed team: only the far team serves, so the near side always
receives (CONTEXT.md section 6). Nothing about it is configured.

A track wears a team's colour when its own colour lies within
``teams.max_colour_distance`` of it. Measured on rally_0001 the two team colours
are 49.4 apart, every long near-side track reads within 24 of the near colour,
and 25 is the radius at which no colour can be in reach of both.

Past a team's colour is that team
---------------------------------
A track out of reach of both team colours whose colour lies past one of them,
on the side away from the other, and within ``teams.max_colour_distance`` of the
line through the two, wears that team's jersey, only more saturated: it is
further from the other team than that team's own colour is. Decided by the
developer 2026-12-14 for rally_0011, where the near team's tracks spread along
a* from 12 to 62 and #24 reads (62, 13): 26 from the near colour (36, 12), 69
from the far (-5, 31), and 11.8 off the line. On rally_0001 and rally_0011 no
other track lies past either colour; blends, officials and the libero all lie
between them. The side check applies as for any team colour.

Three ways to fit neither team
------------------------------
A track whose colour is within reach of neither team colour, and does not lie
past one of them (above), is one of three things, told apart by where its
colour lies:

- **A blend**: within ``teams.max_colour_distance`` of the line *between* the
  two team colours. Torso crops read through an opposing body at the net mix the
  two jerseys and land on that line. On rally_0001 the net fragments lie 3 to 15
  from it.
- **The libero**: off that line, on the near side, and within reach of the
  libero colour, which is the per-axis median of every observation in such
  tracks. On rally_0001 the libero's tracks lie 44 to 51 off the line.
- **Anything else**: off the line and not the libero. The far team's libero
  reads 21 from ours on rally_0001, which is why the search for the libero is
  confined to the near side, the analysed team's.

A blend is never a libero candidate, so a clip with no libero on court reports
none rather than naming a contaminated fragment.

Confidence is the smallest of three parts
-----------------------------------------
- **Separation**: the gap between the team colours as a fraction of twice the
  radius, capped at 1. Below 1 the two reaches overlap and a colour can sit in
  both.
- **Coverage**: the share of the near side's observations, in tracks long enough
  to judge, that were given a team or found to be the libero. Blends and
  strangers on the analysed side are what this stage could not explain.
- **Libero clarity**, when a libero is found: its colour's distance from the
  line between the teams as a fraction of twice the radius, capped at 1. Below 1
  the libero's own reach overlaps the blends.

A team's colour on the other team's side is refused
---------------------------------------------------
A track wearing one team's colour whose median position lies in the other half
gets no team. A player cannot spend half a track across the net, and a jump
displaces the projected feet for a few frames, which the median ignores, so
either the colour or the position is wrong and neither can be trusted. On
rally_0001 all three such tracks were wrong when looked at: a USA player and the
floor wiper, crouched or lunging, whose torso band read the beige floor as the
far team's yellow.

What it deliberately does not do
--------------------------------
It does not join fragments into players: FR-5 fragments tracks mid-rally, and
this stage works per track. It does not assign slots or find serve contact
(FR-9, stages C and D), so the "nobody behind the near baseline at serve
contact" check waits for stage C. It does not read jersey numbers (stage G) or
name the setter (FR-10). It does not identify the far team's libero: only the
near team is analysed.
"""

from __future__ import annotations

import enum
import math
from dataclasses import dataclass
from statistics import median
from typing import Any, Optional, Protocol, Sequence

from src.courtmodel.model import CourtModel
from src.dataset.schema import CourtSide, Point

CONFIG_KEY_MAX_COLOUR = "teams.max_colour_distance"
CONFIG_KEY_MIN_OBSERVATIONS = "teams.min_track_observations"


class TeamError(Exception):
    """Raised when the stage is wired wrongly: bad config or malformed tracks."""


class ConfigLike(Protocol):
    """The only part of the config object this stage uses."""

    def get(self, key: str) -> Any:
        """Return the value for a dotted config key."""
        ...


class ObservationLike(Protocol):
    """One observation of a track, as FR-5 produces it."""

    @property
    def frame_index(self) -> int:
        """Return the frame the observation was made in."""
        ...

    @property
    def court_position(self) -> Point:
        """Return where the player's feet stood, in court metres."""
        ...

    @property
    def appearance(self) -> Sequence[float]:
        """Return the torso colour, compared by straight-line distance."""
        ...


class TrackLike(Protocol):
    """A track, as FR-5 produces it. FR-5's ``Track`` satisfies it."""

    @property
    def track_id(self) -> int:
        """Return the track's identity."""
        ...

    @property
    def observations(self) -> Sequence[ObservationLike]:
        """Return the track's observations in frame order."""
        ...


class Reason(enum.Enum):
    """Why a track was given its team, or none."""

    TEAM_COLOUR = "team colour"
    PAST_TEAM_COLOUR = "past a team colour, away from the other"
    LIBERO_COLOUR = "libero colour"
    BLEND = "blend of both team colours"
    SIDE_CONFLICT = "team colour on the other team's side"
    NO_TEAM_COLOUR = "colour fits no team"
    TOO_SHORT = "too few observations"
    NO_TEAM_COLOURS = "team colours not established"


@dataclass(frozen=True)
class TrackTeam:
    """One track's verdict: its colour, the side it stood on, and its team.

    ``team`` is ``None`` when the track was given no team; ``reason`` says
    which of the ways that happened. A libero track has ``team`` NEAR and
    ``is_libero`` true, as the dataset records it: the libero is a member of the
    analysed team with a contrasting jersey.
    """

    track_id: int
    observation_count: int
    colour: tuple[float, ...]
    side: Optional[CourtSide]
    team: Optional[CourtSide]
    is_libero: bool
    reason: Reason


@dataclass(frozen=True)
class TeamResult:
    """Every track's team, the colours they were judged by, and an account.

    The analysed side is NEAR whenever the team colours were established, by
    the section 1 constraint that only the far team serves.
    """

    tracks: tuple[TrackTeam, ...] = ()
    near_colour: Optional[tuple[float, ...]] = None
    far_colour: Optional[tuple[float, ...]] = None
    libero_colour: Optional[tuple[float, ...]] = None
    separation: float = 0.0
    coverage: float = 0.0
    libero_clarity: Optional[float] = None
    confidence: float = 0.0
    notes: tuple[str, ...] = ()

    @property
    def is_resolved(self) -> bool:
        """Return whether both team colours were established."""
        return self.near_colour is not None and self.far_colour is not None

    @property
    def analysed_side(self) -> Optional[CourtSide]:
        """Return the analysed team's side, or None when unresolved."""
        return CourtSide.NEAR if self.is_resolved else None

    def track(self, track_id: int) -> Optional[TrackTeam]:
        """Return the verdict for one track, or None."""
        for verdict in self.tracks:
            if verdict.track_id == track_id:
                return verdict
        return None

    def team_tracks(self, side: CourtSide) -> tuple[int, ...]:
        """Return the ids of every track on one team, the libero included."""
        return tuple(verdict.track_id for verdict in self.tracks if verdict.team is side)

    def libero_tracks(self) -> tuple[int, ...]:
        """Return the ids of every track found to be the libero."""
        return tuple(verdict.track_id for verdict in self.tracks if verdict.is_libero)

    def side_conflicts(self) -> tuple[int, ...]:
        """Return the ids of every track refused for wearing a team's colour on
        the other team's side."""
        return tuple(
            verdict.track_id for verdict in self.tracks if verdict.reason is Reason.SIDE_CONFLICT
        )


@dataclass
class _Judged:
    """A track while the stage is still deciding about it."""

    track_id: int
    colours: list[tuple[float, ...]]
    colour: tuple[float, ...]
    side: Optional[CourtSide]
    team: Optional[CourtSide] = None
    is_libero: bool = False
    reason: Reason = Reason.NO_TEAM_COLOURS


class TeamSeparator:
    """Say which team each track plays for, and which tracks are the libero (FR-8)."""

    def __init__(self, config: ConfigLike, court: Optional[CourtModel] = None) -> None:
        """Read and validate every threshold, so an unset key fails here."""
        self._court = CourtModel() if court is None else court
        self._max_colour = self._read_number(config, CONFIG_KEY_MAX_COLOUR)
        self._min_observations = self._read_count(config, CONFIG_KEY_MIN_OBSERVATIONS)

    @property
    def max_colour_distance(self) -> float:
        """Return how far a colour may lie from a team's and still wear it."""
        return self._max_colour

    @property
    def min_track_observations(self) -> int:
        """Return how many observations a track needs before it is judged."""
        return self._min_observations

    def separate(self, tracks: Sequence[TrackLike]) -> TeamResult:
        """Judge every track. Raises ``TeamError`` only on malformed input."""
        judged, short = self._prepare(tracks)

        near = self._pooled(entry for entry in judged if entry.side is CourtSide.NEAR)
        far = self._pooled(entry for entry in judged if entry.side is CourtSide.FAR)
        if near is None or far is None:
            verdicts = [self._verdict(entry) for entry in judged] + short
            return TeamResult(
                tracks=self._ordered(verdicts),
                near_colour=near,
                far_colour=far,
                notes=self._unresolved_notes(tracks, judged, near, far),
            )

        for entry in judged:
            self._assign(entry, near, far)
        libero, candidates = self._find_libero(judged)

        gap = math.dist(near, far)
        separation = min(1.0, gap / (2.0 * self._max_colour))
        coverage = self._coverage(judged)
        clarity = None
        if libero is not None:
            clarity = min(1.0, _distance_to_segment(libero, near, far) / (2.0 * self._max_colour))
        parts = [separation, coverage] + ([] if clarity is None else [clarity])

        verdicts = self._ordered([self._verdict(entry) for entry in judged] + short)
        return TeamResult(
            tracks=verdicts,
            near_colour=near,
            far_colour=far,
            libero_colour=libero,
            separation=separation,
            coverage=coverage,
            libero_clarity=clarity,
            confidence=min(parts),
            notes=self._notes(verdicts, near, far, libero, candidates, gap, coverage),
        )

    def _prepare(
        self, tracks: Sequence[TrackLike]
    ) -> tuple[list[_Judged], list[TrackTeam]]:
        """Validate the tracks, and split the long enough from the too short."""
        seen: set[int] = set()
        length: Optional[int] = None
        judged: list[_Judged] = []
        short: list[TrackTeam] = []
        for track in tracks:
            if track.track_id in seen:
                raise TeamError(
                    f"track {track.track_id} appears twice; a track id names one identity"
                )
            seen.add(track.track_id)
            observations = list(track.observations)
            if not observations:
                raise TeamError(
                    f"track {track.track_id} has no observations; FR-5 only "
                    f"confirms a track that was seen"
                )
            colours = []
            for observation in observations:
                colour = tuple(observation.appearance)
                self._check_colour(track.track_id, observation.frame_index, colour)
                if length is None:
                    length = len(colour)
                elif len(colour) != length:
                    raise TeamError(
                        f"track {track.track_id} has a colour of {len(colour)} "
                        f"components in frame {observation.frame_index} where the "
                        f"first colour in the input had {length}; colours measured "
                        f"differently cannot be compared"
                    )
                colours.append(colour)
            colour = _median(colours)
            side = self._side([observation.court_position for observation in observations])
            if len(observations) < self._min_observations:
                short.append(
                    TrackTeam(
                        track_id=track.track_id,
                        observation_count=len(observations),
                        colour=colour,
                        side=side,
                        team=None,
                        is_libero=False,
                        reason=Reason.TOO_SHORT,
                    )
                )
            else:
                judged.append(_Judged(track.track_id, colours, colour, side))
        return judged, short

    def _side(self, positions: Sequence[Point]) -> Optional[CourtSide]:
        """Return the side of the track's per-axis median position."""
        middle = Point(
            x=float(median(point.x for point in positions)),
            y=float(median(point.y for point in positions)),
        )
        return self._court.side_of(middle)

    def _assign(
        self, entry: _Judged, near: tuple[float, ...], far: tuple[float, ...]
    ) -> None:
        """Give a track the team whose colour it wears, or say why it has none."""
        to_near = math.dist(entry.colour, near)
        to_far = math.dist(entry.colour, far)
        within = min(to_near, to_far) <= self._max_colour and to_near != to_far
        along = _along(entry.colour, far, near)
        # Past an end is always nearer that end's team: it lies beyond the
        # midpoint. So the nearer team is the one it lies past.
        past = (along > 1.0 or along < 0.0) and (
            _distance_to_line(entry.colour, far, near) <= self._max_colour
        )
        if within or past:
            team = CourtSide.NEAR if to_near < to_far else CourtSide.FAR
            if entry.side is not None and entry.side is not team:
                entry.reason = Reason.SIDE_CONFLICT
                return
            entry.team = team
            entry.reason = Reason.TEAM_COLOUR if within else Reason.PAST_TEAM_COLOUR
        elif _distance_to_segment(entry.colour, near, far) <= self._max_colour:
            entry.reason = Reason.BLEND
        else:
            entry.reason = Reason.NO_TEAM_COLOUR

    def _find_libero(
        self, judged: Sequence[_Judged]
    ) -> tuple[Optional[tuple[float, ...]], int]:
        """Mark the libero's tracks; return its colour, or None, and how many
        candidates there were.

        The candidates are the near side's tracks whose colour is off the line
        between the teams. Their pooled median is the libero colour, and the
        candidates within reach of it are the libero.
        """
        candidates = [
            entry
            for entry in judged
            if entry.reason is Reason.NO_TEAM_COLOUR and entry.side is CourtSide.NEAR
        ]
        libero = self._pooled(candidates)
        if libero is None:
            return None, 0
        found = False
        for entry in candidates:
            if math.dist(entry.colour, libero) <= self._max_colour:
                entry.team = CourtSide.NEAR
                entry.is_libero = True
                entry.reason = Reason.LIBERO_COLOUR
                found = True
        return (libero if found else None), len(candidates)

    def _coverage(self, judged: Sequence[_Judged]) -> float:
        """Return the share of near-side observations given a team."""
        near = [entry for entry in judged if entry.side is CourtSide.NEAR]
        total = sum(len(entry.colours) for entry in near)
        explained = sum(len(entry.colours) for entry in near if entry.team is not None)
        return explained / total if total else 0.0

    @staticmethod
    def _pooled(entries: Any) -> Optional[tuple[float, ...]]:
        """Return the per-axis median of every observation's colour, or None."""
        colours = [colour for entry in entries for colour in entry.colours]
        return _median(colours) if colours else None

    @staticmethod
    def _verdict(entry: _Judged) -> TrackTeam:
        """Freeze a judged track into its verdict."""
        return TrackTeam(
            track_id=entry.track_id,
            observation_count=len(entry.colours),
            colour=entry.colour,
            side=entry.side,
            team=entry.team,
            is_libero=entry.is_libero,
            reason=entry.reason,
        )

    @staticmethod
    def _ordered(verdicts: Sequence[TrackTeam]) -> tuple[TrackTeam, ...]:
        """Return the verdicts in track id order."""
        return tuple(sorted(verdicts, key=lambda verdict: verdict.track_id))

    def _unresolved_notes(
        self,
        tracks: Sequence[TrackLike],
        judged: Sequence[_Judged],
        near: Optional[tuple[float, ...]],
        far: Optional[tuple[float, ...]],
    ) -> tuple[str, ...]:
        """Explain why the team colours could not be established."""
        if not tracks:
            return ("no tracks were given, so there are no teams to separate",)
        missing = [
            name
            for name, colour in (("near", near), ("far", far))
            if colour is None
        ]
        return (
            f"no track of {self._min_observations} or more observations stands "
            f"in the {' or '.join(missing)} half, so that team's colour cannot be "
            f"established; {len(judged)} of {len(tracks)} tracks were long enough "
            f"to judge",
        )

    def _notes(
        self,
        verdicts: Sequence[TrackTeam],
        near: tuple[float, ...],
        far: tuple[float, ...],
        libero: Optional[tuple[float, ...]],
        candidates: int,
        gap: float,
        coverage: float,
    ) -> tuple[str, ...]:
        """Describe the result, including every reason to distrust it."""
        notes = [
            f"near colour {_format(near)}, far colour {_format(far)}, {gap:.1f} apart "
            f"against a reach of {self._max_colour:g}"
        ]
        if gap < 2.0 * self._max_colour:
            notes.append(
                f"the team colours are less than twice {self._max_colour:g} apart, "
                f"so a colour between them can be in reach of both and goes to the "
                f"nearer"
            )
        counts = {
            reason: sum(1 for verdict in verdicts if verdict.reason is reason)
            for reason in Reason
        }
        notes.append(
            f"{len(self._ids(verdicts, CourtSide.NEAR))} near tracks and "
            f"{len(self._ids(verdicts, CourtSide.FAR))} far tracks by colour, of "
            f"{len(verdicts)}"
        )
        if libero is None and not candidates:
            notes.append(
                "no libero found: no near-side track wears a colour off the line "
                "between the two teams, so stage E runs on convergence alone"
            )
        elif libero is None:
            notes.append(
                f"no libero found: {candidates} near-side tracks wear colours off "
                f"the line between the two teams, but none lies within "
                f"{self._max_colour:g} of their pooled median, so they disagree "
                f"with each other; stage E runs on convergence alone"
            )
        else:
            ids = [verdict.track_id for verdict in verdicts if verdict.is_libero]
            notes.append(f"libero colour {_format(libero)} on tracks {ids}")
        if counts[Reason.PAST_TEAM_COLOUR]:
            ids = [v.track_id for v in verdicts if v.reason is Reason.PAST_TEAM_COLOUR]
            notes.append(
                f"tracks {ids} wear a colour past their team's, away from the other "
                f"team, out of reach of both: a more saturated jersey, given that team"
            )
        if counts[Reason.BLEND]:
            notes.append(
                f"{counts[Reason.BLEND]} tracks read as a blend of both team colours, "
                f"which a torso crop through an opposing body at the net produces"
            )
        if counts[Reason.NO_TEAM_COLOUR]:
            notes.append(
                f"{counts[Reason.NO_TEAM_COLOUR]} tracks wear a colour no team and no "
                f"libero explains: officials, a far-side libero, or a floor wiper"
            )
        if counts[Reason.TOO_SHORT]:
            notes.append(
                f"{counts[Reason.TOO_SHORT]} tracks had fewer than "
                f"{self._min_observations} observations and were not judged"
            )
        conflicting = [
            verdict.track_id for verdict in verdicts if verdict.reason is Reason.SIDE_CONFLICT
        ]
        if conflicting:
            notes.append(
                f"tracks {conflicting} wear one team's colour while their median "
                f"position is on the other side, so they were given no team; a "
                f"torso band reading the floor under a lunging or crouching body "
                f"looks like this"
            )
        notes.append(f"{coverage:.0%} of near-side observations were given a team")
        return tuple(notes)

    @staticmethod
    def _ids(verdicts: Sequence[TrackTeam], side: CourtSide) -> list[int]:
        """Return the ids of the tracks on one team by its colour, libero excluded."""
        return [
            verdict.track_id
            for verdict in verdicts
            if verdict.team is side and not verdict.is_libero
        ]

    @staticmethod
    def _check_colour(track_id: int, frame_index: int, colour: tuple[Any, ...]) -> None:
        """Raise unless every component of a colour is a finite number."""
        if not colour:
            raise TeamError(
                f"track {track_id} has no colour in frame {frame_index}; every "
                f"observation needs one to be judged"
            )
        for value in colour:
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise TeamError(
                    f"track {track_id} has colour {colour!r} in frame {frame_index}; "
                    f"every component must be a finite number"
                )

    @staticmethod
    def _read_number(config: ConfigLike, key: str) -> float:
        """Read one positive number, turning any failure into this stage's error."""
        try:
            value = config.get(key)
        except Exception as error:
            raise TeamError(f"{key} is not available: {error}") from error
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TeamError(f"{key} must be a number, got {value!r}")
        if not math.isfinite(value) or value <= 0:
            raise TeamError(f"{key} must be a positive number, got {value!r}")
        return float(value)

    @staticmethod
    def _read_count(config: ConfigLike, key: str) -> int:
        """Read one whole number of at least 1."""
        try:
            value = config.get(key)
        except Exception as error:
            raise TeamError(f"{key} is not available: {error}") from error
        if isinstance(value, bool) or not isinstance(value, int):
            raise TeamError(f"{key} must be a whole number, got {value!r}")
        if value < 1:
            raise TeamError(f"{key} must be at least 1, got {value!r}")
        return value


def _median(colours: Sequence[tuple[float, ...]]) -> tuple[float, ...]:
    """Return the per-axis median of a list of colours."""
    return tuple(
        float(median(colour[axis] for colour in colours)) for axis in range(len(colours[0]))
    )


def _along(point: Sequence[float], start: Sequence[float], end: Sequence[float]) -> float:
    """Return where a colour projects onto the line from ``start`` to ``end``.

    0 at ``start``, 1 at ``end``; below 0 or above 1 lies past that end.
    """
    direction = [b - a for a, b in zip(start, end)]
    length_squared = sum(component * component for component in direction)
    if length_squared == 0.0:
        return 0.0
    return sum((p - a) * d for p, a, d in zip(point, start, direction)) / length_squared


def _distance_to_line(
    point: Sequence[float], start: Sequence[float], end: Sequence[float]
) -> float:
    """Return the distance from a colour to the infinite line through two others."""
    along = _along(point, start, end)
    direction = [b - a for a, b in zip(start, end)]
    return math.dist(point, [a + along * d for a, d in zip(start, direction)])


def _distance_to_segment(
    point: Sequence[float], start: Sequence[float], end: Sequence[float]
) -> float:
    """Return the distance from a colour to the straight segment between two others."""
    direction = [b - a for a, b in zip(start, end)]
    length_squared = sum(component * component for component in direction)
    if length_squared == 0.0:
        return math.dist(point, start)
    along = sum((p - a) * d for p, a, d in zip(point, start, direction)) / length_squared
    along = min(1.0, max(0.0, along))
    return math.dist(point, [a + along * d for a, d in zip(start, direction)])


def _format(colour: Sequence[float]) -> str:
    """Return a colour for a note, rounded to whole units."""
    return "(" + ", ".join(f"{value:.0f}" for value in colour) + ")"
